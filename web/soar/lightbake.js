// witness's light bake in the browser: the twin of cloudyview/soar/
// lightbake.py. The shader is the same file (shader/lightbake.wgsl, whose
// head says what the walk computes), this host hands it the same field,
// parameters and tables, and for the same field, sun, air and seed it fills
// the same counters. tests/app/test_witness_js.py holds the parameters,
// tables and arithmetic to Python's without a GPU, and
// tests/renderer/test_witness_browser.py runs the two side by side.
//
// What differs from the Python host is how the work is cut, because a page
// must stay alive while it runs, and none of it changes a photon:
// - Nothing blocks. The status is copied into a buffer that is mapped with
//   mapAsync after each batch of dispatches.
// - A batch is a command buffer of dispatches sized to a time budget
//   (budgetS), from a few lanes up: batches.js.
// - The lanes come down to what this device lets one buffer hold.
// A photon's path depends on its number and the seed alone, and the tally
// is integer addition, so none of these moves a count.
//
// The browser's bake is witness's: the field in the air (atmosphere.Air
// with one relative humidity), over a black floor or the path tracer's sea
// (windSpeed). The Python host's sky table and its test of the unscattered
// beam are not here.
//
// A signal stops it after the batch in flight; the bake then throws, since
// a light with fewer rounds than asked is not the light asked for.

"use strict";

import { BatchSize } from "./batches.js";
import { BrickBuilder, brickDims } from "./bricks.js";
import { closeAllocations, openAllocations, retireAfterSubmittedWork } from "./gpu.js";
import { formSwitches, loadPrograms, specializeShader } from "./shader.js";
import { structLayout } from "./structs.js";
import { packUniforms } from "./uniforms.js";
import { checkBox, evenLevels, heightAt, heightTable, heightTableDummy,
         heightTableTexture, thinnest, uneven } from "./levels.js";
import { DEFAULT_OCEAN_REFLECTANCE, SURFACE_FRAME_TILES,
         UNIFORM_NBYTES } from "./constants.js";
import { BUDGET_S, COX_MUNK, LUM, SUN_HALF_ANGLE_DEG, SUN_IRRADIANCE,
         WIND_RANGE_M_S, phaseBufferOf } from "./pathtracer.js";
import { airNumbers } from "./behold.js";

// lightbake.py's constants, pinned to them by test.
export const CELL_VOXELS = 4;
export const LANE_NBYTES = 128;
export const STATUS_NBYTES = 44;
export const WORKGROUP = 64;
export const ROW = 1 << 21;
export const DEFAULT_LANES = 1 << 18;
export const STEPS = 8;
export const MAX_ROUND_PHOTONS = 2 ** 31;
export const PACK_SHARE = 0.5;
export const PACK_FLOOR = 4096;
export const UNIT_HEADROOM = 16.0;
export const UNIT_TARGET = 2.0 ** 28;
export const UNIT_CEILING = 2.0 ** 30;
export const COUNTER_HALF = 2.0 ** 31;
export const LEVEL_DZ = 250.0;
export const LEVELS = 160;
export const LEVEL_COPIES = 8;
// lightbake.py CUT_SHARE_MAX: the largest share of the sun's photons that
// may be cut off at lightbake.wgsl's LB_MAX_EVENTS; more voids the bake.
export const CUT_SHARE_MAX = 1e-6;
export const MU_BINS = 24;
export const PHI_BINS = 16;
export const LEVEL_TAIL = 12;
export const LEVEL_HEADROOM_M = 20000.0;
export const GRID_M = 1000.0;
export const GRID_MAX = 512;
export const GRID_HEADROOM_M = 2000.0;
export const GRID_CLEAR_MIN = 0.05;
// witness.py's: the photons and rounds of a bake.
// cloudyview.witness's DEFAULT_PHOTONS: the middle of the sun screen's
// three counts (witnessscreen.js PHOTON_CHOICES).
export const DEFAULT_PHOTONS = 10_000_000;
export const DEFAULT_ROUNDS = 8;
// The status words (lightbake.wgsl LbStatus).
const S_DONE = 1, S_FINISHED = 2, S_OVERFLOW = 3, S_VIOLATIONS = 4,
      S_PACKED = 5, S_EVENTS_LOW = 6, S_EVENTS_HIGH = 7, S_CUT = 8,
      S_LARGEST = 9, S_FOLDED = 10;

/** CPython's math.radians: the degrees times one constant, rounded once. */
const radians = (deg) => deg * (Math.PI / 180.0);

/** Python's round() of a float to an int: halves to even. */
export function roundHalfEven(x) {
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 ? 2 * Math.round(x / 2) : r;
}

// -- numpy's arithmetic, where the light's numbers depend on it -----------

const _dv = new DataView(new ArrayBuffer(8));
/** A finite double as m 2^e, m a BigInt. */
function dyadic(x) {
  if (x === 0) return [0n, 0];
  _dv.setFloat64(0, x);
  const hi = _dv.getUint32(0);
  const lo = _dv.getUint32(4);
  const exp = (hi >>> 20) & 0x7ff;
  let m = (BigInt(hi & 0xfffff) << 32n) | BigInt(lo);
  let e = -1074;
  if (exp !== 0) {
    m |= 1n << 52n;
    e = exp - 1075;
  }
  return [hi >>> 31 ? -m : m, e];
}

/** x y + z rounded once (an FMA), for doubles whose result is normal. */
export function fma(x, y, z) {
  const [mx, ex] = dyadic(x);
  const [my, ey] = dyadic(y);
  const [mz, ez] = dyadic(z);
  const ep = ex + ey;
  const e = Math.min(ep, ez);
  const s = (mx * my << BigInt(ep - e)) + (mz << BigInt(ez - e));
  // Number(BigInt) rounds to nearest, ties to even; the power of two is
  // then exact.
  return Number(s) * 2 ** e;
}

/** numpy's dot of two float64 3-vectors, as it rounds it (OpenBLAS's
 *  ddot: a product, then two FMAs). */
export function dot3(a, b) {
  return fma(a[2], b[2], fma(a[1], b[1], a[0] * b[0]));
}

// -- the air and the geometry ---------------------------------------------

/**
 * lightbake.air_description of an atmosphere.Air of dry haze `hazeDry`
 * (m^-1 at the ground) and one relative humidity: the air as the bake and
 * the march take it, keys as Python's.
 */
export function witnessAir({ hazeDry, relativeHumidity }) {
  if (typeof relativeHumidity !== "number") {
    throw new Error("witness takes one relative humidity for the whole air, " +
                    "a number from 0 to 1");
  }
  const n = airNumbers({ hazeDry, relativeHumidity });
  return { rayleigh: [...n.rayleigh], rayleigh_height: n.rayleigh_height,
           haze: n.haze_most, haze_height: n.haze_height,
           haze_albedo: [...n.haze_albedo], haze_g: n.haze_g,
           haze_dry: hazeDry, relative_humidity: relativeHumidity };
}

/** What a floor is called: null black, else the sea's wind (m/s). */
function floorName(windSpeed) {
  return windSpeed === null ? "a black floor" : `the sea at ${windSpeed} m/s`;
}

/**
 * Raise unless a light made over the floor `made` (null black, else the
 * sea's wind, m/s) may be marched over the floor `asked`: a light in air is
 * marched only over the floor it was made over, since the sea's light is in
 * its cloud and its air (lightbake.py BakedLight.require_floor).
 */
export function requireFloor(made, asked) {
  if (made !== asked) {
    throw new Error(`this lighting was made over ${floorName(made)}; witness ` +
                    `here draws ${floorName(asked)}`);
  }
}

/** Whether two airs (witnessAir's) are the same, to the bit. */
export function sameAir(a, b) {
  if (a === b) return true;
  if (!a || !b) return false;
  const keys = Object.keys(a);
  return keys.length === Object.keys(b).length &&
         keys.every((k) => JSON.stringify(a[k]) === JSON.stringify(b[k]));
}

/** The unit vector toward the sun: azimuth from +y (north) toward +x
 *  (east), elevation above the horizon (lightbake.sun_direction). */
export function sunDirection(azimuthDeg, elevationDeg) {
  const az = radians(azimuthDeg);
  const el = radians(elevationDeg);
  return [Math.sin(az) * Math.cos(el), Math.cos(az) * Math.cos(el),
          Math.sin(el)];
}

/**
 * The tally's cells over a field: { cellVoxels, cellDims, cells, cellSize,
 * voxel }, as LightBaker sets them. `zLevels` null for levels even over
 * the box.
 */
export function cellGeometry({ shape, bmin, bmax, periodic, cellVoxels = CELL_VOXELS }) {
  const c = cellVoxels;
  if (!(Number.isInteger(c) && c >= 1)) {
    throw new Error(`cellVoxels is a whole number, 1 or more; got ${c}`);
  }
  const [nx, ny] = shape;
  if (periodic && (nx % c || ny % c)) {
    throw new Error(`a tiled field's cells must tile its sides: ${nx} x ${ny} ` +
                    `voxels are not whole cells of ${c}`);
  }
  const voxel = [0, 1, 2].map((k) => (bmax[k] - bmin[k]) / shape[k]);
  const cellDims = brickDims(shape, c);
  return { cellVoxels: c, cellDims,
           cells: cellDims[0] * cellDims[1] * cellDims[2],
           cellSize: voxel.map((v) => v * c), voxel };
}

/** The heights of the z faces of `count` cells of `per` levels (count + 1):
 *  FieldOnDevice.cell_faces_z. */
export function cellFacesZ({ bmin, voxel, zLevels }, per, count) {
  const out = new Float64Array(count + 1);
  for (let k = 0; k <= count; k++) {
    out[k] = zLevels ? heightAt(zLevels, k * per - 0.5)
                     : bmin[2] + k * (voxel[2] * per);
  }
  return out;
}

/** Each cell's (low, high) along each axis, cut at the box's face. */
function cellBounds(field, geom) {
  const out = [];
  for (let k = 0; k < 3; k++) {
    const n = geom.cellDims[k];
    const lo = new Float64Array(n);
    const hi = new Float64Array(n);
    if (k === 2 && field.zLevels) {
      const faces = cellFacesZ({ ...field, voxel: geom.voxel }, geom.cellVoxels, n);
      for (let i = 0; i < n; i++) {
        lo[i] = faces[i];
        hi[i] = Math.min(faces[i + 1], field.bmax[2]);
      }
    } else {
      for (let i = 0; i < n; i++) {
        lo[i] = field.bmin[k] + i * geom.cellSize[k];
        hi[i] = Math.min(lo[i] + geom.cellSize[k], field.bmax[k]);
      }
    }
    out.push([lo, hi]);
  }
  return out;
}

/** Each cell's volume inside the box (m^3), in cell order
 *  (LightBaker.cell_volumes). */
export function cellVolumes(field, geom) {
  const lengths = cellBounds(field, geom).map(([lo, hi]) =>
    lo.map((v, i) => hi[i] - v));
  const [cx, cy, cz] = geom.cellDims;
  const out = new Float64Array(geom.cells);
  for (let x = 0; x < cx; x++) {
    for (let y = 0; y < cy; y++) {
      const xy = lengths[0][x] * lengths[1][y];
      for (let z = 0; z < cz; z++) out[(x * cy + y) * cz + z] = xy * lengths[2][z];
    }
  }
  return out;
}

/**
 * The column the walk wraps over, for a field in air: its period and low
 * corner (m), the sun's photons' area across the beam, and the air's grid
 * (lightbake.wgsl's head): its columns along x and y, their size (m), and
 * its dimensions with the levels.
 */
export function airColumn({ bmin, bmax, periodic, margin, sunAzimuth,
                            sunElevation, levelDz = LEVEL_DZ, levels = LEVELS,
                            gridM = GRID_M }) {
  const ext = [0, 1, 2].map((k) => bmax[k] - bmin[k]);
  const toward = sunDirection(sunAzimuth, sunElevation);
  const period = [ext[0] + 2.0 * margin, ext[1] + 2.0 * margin];
  const domainLo = [bmin[0] - margin, bmin[1] - margin];
  if (!(gridM > 0)) throw new Error(`gridM is a width (m), more than 0; got ${gridM}`);
  const gridXY = period.map((v) => Math.min(Math.max(roundHalfEven(v / gridM), 1),
                                             GRID_MAX));
  return {
    period, domainLo, toward,
    sunArea: period[0] * period[1] * toward[2],
    skyArea: ext[0] * ext[1],
    gridCell: [period[0] / gridXY[0], period[1] / gridXY[1]],
    gridDims: [gridXY[0], gridXY[1],
               Math.min(levels, Math.ceil((bmax[2] + GRID_HEADROOM_M) / levelDz))],
  };
}

/** The words of the air's profile buffer before its grid. */
// How the bake draws a scattering's angle in cloud, in describePhase's
// hash (lightbake.py's PHASE_DRAW, ASCII): a light baked another way is
// refused.
export const PHASE_DRAW = "one angle from the channels' mean phase function";

/**
 * What the cloud scatters with, as lightbake.py's describe_phase names it: a
 * SHA-256 of the bake's tables as the GPU reads them (phaseBufferOf of
 * liquid and, with `hasIce`, ice), then PHASE_DRAW, then each one's
 * coalbedo as float64, or "none" for absent ice. A lighting carries it, and
 * a march over another phase function refuses the lighting. Hex.
 */
export async function describePhase(pkg, hasIce) {
  const tables = phaseBufferOf(pkg, ["liquid", hasIce ? "ice" : null]);
  const coalbedo = (c) => new Uint8Array(Float64Array.from(c).buffer);
  const parts = [new Uint8Array(tables.buffer, tables.byteOffset, tables.byteLength),
                 new TextEncoder().encode(PHASE_DRAW),
                 coalbedo(pkg.meta.liquid_coalbedo),
                 hasIce ? coalbedo(pkg.meta.ice_coalbedo)
                        : new TextEncoder().encode("none")];
  const bytes = new Uint8Array(parts.reduce((n, a) => n + a.length, 0));
  let at = 0;
  for (const a of parts) {
    bytes.set(a, at);
    at += a.length;
  }
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  return Array.from(digest, (b) => b.toString(16).padStart(2, "0")).join("");
}

export function levelWords(levels) {
  return LEVEL_COPIES * (3 * levels * MU_BINS * PHI_BINS + LEVEL_TAIL);
}

/** Where LbParams' members sit (structs.js Layout), from the bake's module. */
export function paramsLayout(source) {
  return structLayout(source, "LbParams");
}

/**
 * The shader's LbParams, laid out by `layout` (paramsLayout), for a bake in
 * air, but for the members each round sets (roundParams). Every argument of
 * the rest is a plain number or array, as
 * LightBaker.bake computes them. `windSpeed` (m/s) makes the floor the sea,
 * as the march's params take it; null leaves it black.
 */
export function bakeParams(layout, {
  cellDims, cellSize, cells, cellVoxels, sunIrradiance, liquidCoalbedo,
  iceCoalbedo, hasIce, seed, weightRoulette, sunHalfAngleDeg, skyArea,
  sunArea, air, margin, period, domainLo, levelDz, levels, gridCell,
  gridDims, windSpeed = null,
}) {
  const e = Array.from(sunIrradiance);
  const eRef = dot3(e, LUM);
  const v = {};
  v.cell_dims = cellDims;
  v.steps = STEPS;
  v.cell_size = cellSize;
  v.cells = cells;
  v.cell_voxels = cellVoxels;
  v.sun_weight = e.map((x) => x / eRef);
  v.liquid_albedo = Array.from(liquidCoalbedo, (c) => 1.0 - c);
  v.seed = seed;
  if (iceCoalbedo) v.ice_albedo = Array.from(iceCoalbedo, (c) => 1.0 - c);
  v.has_ice = hasIce ? 1 : 0;
  v.band0_only = 0;
  v.weight_roulette = weightRoulette;
  v.sun_one_minus_cos = 2.0 * Math.sin(0.5 * radians(sunHalfAngleDeg)) ** 2;
  v.sky_scale = 1.0 / (eRef * skyArea);
  v.shadow_area = sunArea;
  v.rayleigh = air.rayleigh;
  v.rayleigh_height = air.rayleigh_height;
  v.haze_albedo = air.haze_albedo;
  v.haze = air.haze;
  v.haze_height = air.haze_height;
  v.haze_g = air.haze_g;
  v.air_on = 1;
  v.margin = margin;
  v.period = period;
  v.domain_lo = domainLo;
  v.level_dz = levelDz;
  v.levels = levels;
  v.grid_cell = gridCell;
  v.grid_base = levelWords(levels);
  v.grid_dims = gridDims;
  if (windSpeed !== null) {
    v.sea_on = 1;
    v.sea_alpha2 = COX_MUNK[0] + COX_MUNK[1] * windSpeed;
  }
  return layout.pack(v);
}

/** The members a round sets (lightbake.py's round_params), into `p`. The units
 *  are the host's to rescale between rounds. */
export function roundParams(layout, p, { source = 0, perRound, first, unit,
                                         levelUnit, gridUnit, steps = STEPS }) {
  layout.write(p, { steps, tickets: perRound, photon_base: first, source, unit,
                    level_unit: levelUnit, grid_unit: gridUnit });
  return p;
}

/** A unit rescaled after a round whose largest counter was `top`, by the
 *  rule lightbake.py keeps each of its units under. Throws where that is past
 *  half a counter's range: another may have wrapped (shader/lightbake.wgsl:
 *  Integer tallies). */
function rescaled(unit, top, alsoLow) {
  if (top >= COUNTER_HALF) {
    throw new Error(`a tally counter came to ${top} in a round of the photon ` +
                    "density, past half its range, so another may have wrapped; " +
                    "the result is void");
  }
  if (top > UNIT_CEILING || (alsoLow && top > 0 && top < UNIT_TARGET / 64)) {
    return unit * (UNIT_TARGET / top);
  }
  return unit;
}

// -- what the counters come to ---------------------------------------------

/**
 * The cells' flux and its noise from the four running sums (lb_sum_r, _g,
 * _b, _sq, float32 per cell), as LightBaker.bake makes them: flux (cells x
 * 3) and the standard error of its luminance (cells), float32, in the units
 * of the sun's irradiance.
 */
export function cellFlux(sums, { rounds, eRef, area, perRound, volumes }) {
  const n = volumes.length;
  const flux = new Float32Array(n * 3);
  const se = new Float32Array(n);
  const [r, g, b, sq] = sums;
  const [l0, l1, l2] = LUM;
  const energy = eRef * area;
  // Per cell, with nothing made per cell: this runs over every cell of the
  // box (some 25 M over congestus).
  for (let i = 0; i < n; i++) {
    const conv = energy / (perRound * volumes[i]);
    const ri = r[i], gi = g[i], bi = b[i];
    flux[3 * i] = ri / rounds * conv;
    flux[3 * i + 1] = gi / rounds * conv;
    flux[3 * i + 2] = bi / rounds * conv;
    const lum = (ri * l0 + gi * l1 + bi * l2) / rounds;
    const variance = Math.max(sq[i] / rounds - lum * lum, 0.0) *
                     rounds / (rounds - 1);
    se[i] = Math.sqrt(variance / rounds) * conv;
  }
  return { flux, se };
}

/**
 * The air's profile from each round's counters summed over the copies
 * (rounds of Float64Array, 3 levels MU_BINS PHI_BINS + LEVEL_TAIL, in
 * weight metres): LightBaker._profile. Returns the flux per level (levels
 * x 3), its luminance's standard error, the radiance by direction (levels
 * x MU_BINS x PHI_BINS x 3), all float32, and what left the column.
 */
export function profileOf(roundRows, { levels, levelDz, perWeight, period }) {
  const n = roundRows.length;
  const area = period[0] * period[1];
  const scale = perWeight / (area * levelDz);
  const bins = MU_BINS * PHI_BINS;
  const words = 3 * levels * bins;
  const fluxes = roundRows.map((row) => {
    const f = new Float64Array(levels * 3);
    for (let l = 0; l < levels; l++) {
      for (let c = 0; c < 3; c++) {
        let s = 0;
        for (let k = 0; k < bins; k++) s += row[(l * bins + k) * 3 + c] * scale;
        f[l * 3 + c] = s;
      }
    }
    return f;
  });
  const profile = new Float32Array(levels * 3);
  const profileSe = new Float32Array(levels);
  for (let l = 0; l < levels; l++) {
    for (let c = 0; c < 3; c++) {
      let s = 0;
      for (const f of fluxes) s += f[l * 3 + c];
      profile[l * 3 + c] = s / n;
    }
    const lum = fluxes.map((f) => f[l * 3] * LUM[0] + f[l * 3 + 1] * LUM[1] +
                                  f[l * 3 + 2] * LUM[2]);
    const mean = lum.reduce((a, v) => a + v, 0) / n;
    const ss = lum.reduce((a, v) => a + (v - mean) ** 2, 0);
    profileSe[l] = Math.sqrt(ss / (n - 1)) / Math.sqrt(n);
  }
  const profileRadiance = new Float32Array(words);
  const perSr = bins / (4 * Math.PI);
  for (let i = 0; i < words; i++) {
    let s = 0;
    for (const row of roundRows) s += row[i] * scale;
    profileRadiance[i] = s / n * perSr;
  }
  const tail = [];
  for (let k = 0; k < LEVEL_TAIL; k++) {
    let s = 0;
    for (const row of roundRows) s += row[words + k];
    tail.push(s / n * perWeight / (area * levelDz));
  }
  return { profile, profileSe, profileRadiance,
           leaving: { top: tail.slice(0, 3), floor: tail.slice(3, 6),
                      wall: tail.slice(6, 9), sea: tail.slice(9, 12) } };
}

/**
 * The clear volume of each of the air's grid cells (m^3), in (gx, gy, gz)
 * order: its volume less its overlap with the cells of the box that have
 * cloud (majorant above 0). LightBaker._grid_clear.
 */
export function gridClear(field, geom, majorants, { gridDims, gridCell, domainLo, levelDz }) {
  const bounds = cellBounds(field, geom);
  const edgesLo = [domainLo[0], domainLo[1], 0.0];
  const steps = [gridCell[0], gridCell[1], levelDz];
  // Per axis, each cell's overlaps with the grid's bins: [bin, metres].
  const overlaps = [0, 1, 2].map((k) => {
    const [lo, hi] = bounds[k];
    const g = gridDims[k];
    return Array.from(lo, (a, i) => {
      const b = hi[i];
      const out = [];
      const first = Math.max(0, Math.floor((a - edgesLo[k]) / steps[k]) - 1);
      for (let j = first; j < g; j++) {
        const e0 = edgesLo[k] + j * steps[k];
        if (e0 > b) break;
        const e1 = edgesLo[k] + (j + 1) * steps[k];
        const m = Math.min(b, e1) - Math.max(a, e0);
        if (m > 0) out.push([j, m]);
      }
      return out;
    });
  });
  const [gx, gy, gz] = gridDims;
  const cloudy = new Float64Array(gx * gy * gz);
  const [cx, cy, cz] = geom.cellDims;
  for (let x = 0; x < cx; x++) {
    for (let y = 0; y < cy; y++) {
      for (let z = 0; z < cz; z++) {
        if (!(majorants[(x * cy + y) * cz + z] > 0)) continue;
        for (const [i, mx] of overlaps[0][x]) {
          for (const [j, my] of overlaps[1][y]) {
            for (const [k, mz] of overlaps[2][z]) {
              cloudy[(i * gy + j) * gz + k] += mx * my * mz;
            }
          }
        }
      }
    }
  }
  const full = gridCell[0] * gridCell[1] * levelDz;
  return cloudy.map((v) => Math.max(full - v, 0.0));
}

/**
 * The air's grid from its sums over rounds (gridSum: cells x 3 and
 * gridSq: cells, in weight metres), as LightBaker.bake makes it: flux
 * (gx, gy, gz, 3) and its luminance's standard error, float32. A cell with
 * less than GRID_CLEAR_MIN of it clear takes the profile's flux.
 */
export function gridFlux(gridSum, gridSq, { rounds, clear, gridCell, levelDz,
                                           perWeight, profile, gridDims }) {
  const cells = clear.length;
  const full = gridCell[0] * gridCell[1] * levelDz;
  const gz = gridDims[2];
  const grid = new Float32Array(cells * 3);
  const gridSe = new Float32Array(cells);
  const [l0, l1, l2] = LUM;
  const least = GRID_CLEAR_MIN * full;
  for (let i = 0; i < cells; i++) {
    const seen = clear[i] >= least;
    const conv = seen ? perWeight / Math.max(clear[i], 1.0) : 0.0;
    const m0 = gridSum[3 * i] / rounds;
    const m1 = gridSum[3 * i + 1] / rounds;
    const m2 = gridSum[3 * i + 2] / rounds;
    const lum = m0 * l0 + m1 * l1 + m2 * l2;
    const variance = Math.max(gridSq[i] / rounds - lum * lum, 0.0) *
                     rounds / (rounds - 1);
    const z = i % gz;
    grid[3 * i] = seen ? m0 * conv : profile[3 * z];
    grid[3 * i + 1] = seen ? m1 * conv : profile[3 * z + 1];
    grid[3 * i + 2] = seen ? m2 * conv : profile[3 * z + 2];
    gridSe[i] = Math.sqrt(variance / rounds) * conv;
  }
  return { grid, gridSe };
}

// -- the field on the GPU ---------------------------------------------------

const LAYOUTS = new WeakMap();

/** Group 0 as uniforms.wgsl declares it, seen from compute and from the
 *  fragment stage (the march on screen, lightmarch/screen.wgsl lm_screen), and the
 *  empty group 1: one of each per device, for the bake's and the march's
 *  pipelines alike. */
export function witnessLayouts(device) {
  let out = LAYOUTS.get(device);
  if (out) return out;
  const vis = GPUShaderStage.COMPUTE | GPUShaderStage.FRAGMENT;
  const tex3d = { sampleType: "float", viewDimension: "3d" };
  const table = { sampleType: "unfilterable-float", viewDimension: "2d" };
  const scene = device.createBindGroupLayout({
    label: "witness-scene",
    entries: [
      { binding: 0, visibility: vis, buffer: { type: "uniform" } },
      { binding: 1, visibility: vis, texture: tex3d },
      { binding: 2, visibility: vis, sampler: { type: "filtering" } },
      { binding: 3, visibility: vis,
        texture: { sampleType: "float", viewDimension: "2d" } },
      { binding: 4, visibility: vis, sampler: { type: "filtering" } },
      { binding: 5, visibility: vis, texture: tex3d },
      { binding: 6, visibility: vis, sampler: { type: "filtering" } },
      { binding: 7, visibility: vis, texture: tex3d },
      { binding: 8, visibility: vis, texture: tex3d },
      { binding: 9, visibility: vis, texture: table },
      { binding: 10, visibility: vis, texture: table },
      { binding: 11, visibility: vis,
        texture: { sampleType: "uint", viewDimension: "3d" } },
    ],
  });
  const empty = device.createBindGroupLayout({ label: "witness-empty", entries: [] });
  out = { scene, empty,
          emptyGroup: device.createBindGroup({ layout: empty, entries: [] }) };
  LAYOUTS.set(device, out);
  return out;
}

/**
 * A field as the bake and the march read it: the twin of lightbake.py's
 * FieldOnDevice, over textures the app already holds. `store` is the
 * extinction as it is stored (fieldbricks.js FieldStore), `iceView` the ice
 * fraction (r8unorm) or null, `zLevels` the heights of the levels (each read
 * at its own where they are uneven; null for levels even over the box).
 * `nest` is a finer field inside it, or null: { view, shape, bmin, bmax,
 * zLevels }, every voxel in one texture. It tapers to nothing at its edges,
 * also in a tiled field, whose every tile it stands in.
 */
export class FieldOnDevice {
  constructor(device, { store, bmin, bmax, periodic,
                        zLevels = null, iceView = null, nest = null }) {
    this.device = device;
    this.store = store;
    const shape = this.shape = [...store.shape];
    this.bmin = [...bmin];
    this.bmax = [...bmax];
    this.periodic = Boolean(periodic);
    this.iceView = iceView;
    this.nest = nest;
    // The coarse copies of it that far cloud is read from (farcopy.js), where
    // the screen that draws it holds them (quickscreen.js holdFarCopy).
    this.far = null;
    if (!this.bmax.every((b, k) => b > this.bmin[k])) {
      throw new Error("bmax must exceed bmin on every axis");
    }
    const limit = device.limits.maxTextureDimension3D;
    if (Math.max(...shape) > limit) {
      throw new Error(`Volume ${shape.join("x")} exceeds this device's 3D ` +
                      `texture limit of ${limit} on one axis.`);
    }
    [this.zLevels, this.nestZ] = unevenLevels({ shape, bmin: this.bmin, bmax: this.bmax,
                                                zLevels, nest });
    this.uneven = this.zLevels !== null;
    const voxelOf = (f) => [0, 1, 2].map((k) => (f.bmax[k] - f.bmin[k]) / f.shape[k]);
    this.voxel = voxelOf(this);
    // What the march's steps are counted in: the smallest voxel side, on
    // uneven levels the horizontal one (lightmarch/field.wgsl lm_step_near
    // shortens the steps where the levels are closer than that).
    const side = (voxel) => (this.uneven ? Math.min(voxel[0], voxel[1])
                                         : Math.min(...voxel));
    this.stepVoxel = side(this.voxel);
    // The least a step is of that anywhere (volume.wgsl level_step_share).
    this.finest = this.uneven ? Math.min(1.0, thinnest(this.zLevels) / this.stepVoxel) : 1.0;
    if (nest) {
      this.nestVoxel = voxelOf(nest);
      const fine = Math.min(side(this.nestVoxel), this.uneven ? thinnest(this.nestZ) : Infinity);
      this.finest = Math.min(this.finest, fine / this.stepVoxel);
    }
    const d = device;
    const linear = { magFilter: "linear", minFilter: "linear" };
    this.clampSampler = d.createSampler({
      addressModeU: "clamp-to-edge", addressModeV: "clamp-to-edge",
      addressModeW: "clamp-to-edge", ...linear });
    this.wrapSampler = d.createSampler({
      addressModeU: "clamp-to-edge", addressModeV: "repeat",
      addressModeW: "repeat", ...linear });
    // What the field stands on (setSurface), and its tile's sampler, bound at
    // 3 and 4 where a view stands on it.
    this.surface = null;
    this.tileSampler = d.createSampler({
      addressModeU: "repeat", addressModeV: "repeat", ...linear,
      mipmapFilter: "linear" });
    const usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST;
    this.dummy3d = d.createTexture({ label: "witness-dummy-3d", size: [1, 1, 1],
                                     dimension: "3d", format: "r16float", usage });
    d.queue.writeTexture({ texture: this.dummy3d }, new Uint16Array([0]),
                         { bytesPerRow: 2, rowsPerImage: 1 }, [1, 1, 1]);
    this.dummy2d = d.createTexture({ label: "witness-dummy-2d", size: [1, 1, 1],
                                     dimension: "2d", format: "rgba16float", usage });
    d.queue.writeTexture({ texture: this.dummy2d }, new Uint16Array(4),
                         { bytesPerRow: 8, rowsPerImage: 1 }, [1, 1, 1]);
    // Bindings 9 and 10, the levels' height tables (uniforms.wgsl), of the
    // field and of its nest: stand-ins where levels are even.
    this.dummyTable = heightTableDummy(d);
    const table = (z, label) =>
      (z ? heightTableTexture(d, heightTable(z), label) : this.dummyTable);
    this.levelTable = table(this.zLevels, "witness-level-z");
    this.nestTable = table(this.nestZ, "witness-nest-level-z");
    this.layouts = witnessLayouts(d);
    this.uniformBuf = d.createBuffer({
      label: "witness-uniforms", size: UNIFORM_NBYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  }

  get nested() { return this.nest !== null; }

  /** What a view of this field may stand on: `view` its tile, the sea's waves
   *  or the city's ground (scene.js), and `state` what the uniform block says
   *  of it (packUniforms), which the march's own sea does not read. */
  setSurface(view, state = {}) {
    this.surface = { view, state };
  }

  /** The uniform block's scene (FieldOnDevice.scene_state): the box and the
   *  nest's, and what the field stands on. */
  sceneState() {
    return { bmin: this.bmin, bmax: this.bmax, periodic: this.periodic, oceanZ: 0.0,
             oceanReflectance: DEFAULT_OCEAN_REFLECTANCE, oceanFifDx: 0.1,
             oceanTileExtent: 102.4,
             surfacePeriodM: SURFACE_FRAME_TILES.ocean * 102.4, oceanEnabled: false, oceanMaxLod: 10,
             nested: this.nested, nestBmin: this.nest?.bmin, nestBmax: this.nest?.bmax,
             clockPeriodS: null, fieldShape: this.store.shape, ...this.surface?.state };
  }

  /** The uniform block's words for this sun and `view` (packUniforms'
   *  view; by default FieldOnDevice.write_uniforms' stand-in). */
  uniforms(sunAzimuth, sunElevation, view = null) {
    view ??= { camera: { position: this.bmin, azimuth: 0.0, elevation: 0.0,
                         fov: 40.0 },
               outputSize: [64, 64], renderSize: [64, 64],
               sunAzimuth, sunElevation };
    return packUniforms(this.sceneState(), view);
  }

  writeUniforms(sunAzimuth, sunElevation, view = null) {
    const words = this.uniforms(sunAzimuth, sunElevation, view);
    this.device.queue.writeBuffer(this.uniformBuf, 0, words);
    return words;
  }

  /** Group 0 (FieldOnDevice.scene_group): the uniform block (this field's own,
   *  or `uniformBuf`), the field and its nest, the ice, the optical depth
   *  toward the sun at binding 7 when given, and with `surface` the tile of
   *  what the field stands on at binding 3. */
  sceneGroup(lightTauView = null, uniformBuf = this.uniformBuf, { surface = false } = {}) {
    if (surface && !this.surface) {
      throw new Error("a view that stands on something, and the field holds no " +
                      "tile of it (setSurface)");
    }
    return this.device.createBindGroup({
      label: "witness-scene", layout: this.layouts.scene,
      entries: [
        { binding: 0, resource: { buffer: uniformBuf } },
        { binding: 1, resource: this.store.view },
        { binding: 2, resource: this.clampSampler },
        { binding: 3, resource: surface ? this.surface.view : this.dummy2d.createView() },
        { binding: 4, resource: surface ? this.tileSampler : this.clampSampler },
        { binding: 5, resource: this.nest?.view ?? this.dummy3d.createView() },
        { binding: 6, resource: this.wrapSampler },
        { binding: 7, resource: lightTauView ?? this.dummy3d.createView() },
        { binding: 8, resource: this.iceView ?? this.dummy3d.createView() },
        { binding: 9, resource: this.levelTable.createView() },
        { binding: 10, resource: this.nestTable.createView() },
        { binding: 11, resource: this.store.indexView },
      ],
    });
  }

  destroy() {
    retireAfterSubmittedWork(this.device, ...new Set([
      this.dummy3d, this.dummy2d, this.dummyTable, this.levelTable, this.nestTable,
      this.uniformBuf, ...(this.far ? [this.far.tex] : [])]));
  }
}

/** The heights of a field's levels and of its nest's where either's are
 *  uneven, else [null, null]: one switch says how both are read, so then one
 *  whose levels are even, or whose heights are not known, is given the even
 *  ones of its box. */
function unevenLevels({ shape, bmin, bmax, zLevels, nest }) {
  const checked = (f, z) => (z == null ? null
    : checkBox(z, f.bmin[2], f.bmax[2], f.shape[2]));
  const outer = checked({ shape, bmin, bmax }, zLevels);
  const inner = nest && checked(nest, nest.zLevels);
  if (!((outer && uneven(outer)) || (inner && uneven(inner)))) return [null, null];
  return [outer ?? evenLevels(shape[2], bmin[2], bmax[2]),
          nest && (inner ?? evenLevels(nest.shape[2], nest.bmin[2], nest.bmax[2]))];
}

/** What of a field the programs that read it are specialized for (shader.js
 *  formSwitches): its tiling, whether it has a nest, whether its levels are
 *  uneven, and whether it is stored as bricks. Of a FieldOnDevice, or of a
 *  scene drawn as `periodic`. */
export function fieldForm(field, periodic = field.periodic) {
  const { store, bmin, bmax, zLevels, nest } = field;
  return { periodic: Boolean(periodic), nested: Boolean(nest),
           uneven: unevenLevels({ shape: store.shape, bmin, bmax, zLevels,
                                  nest })[0] !== null,
           bricks: store.bricks };
}

/** The texts the bake's, the quick light's and the march's programs are
 *  joined from, under `shaderBase` (soar's shader/ folder). */
export async function loadWitnessSources(shaderBase) {
  const s = await loadPrograms(shaderBase, ["lightbake", "lightmarch", "bricks",
                                           "quicklight"]);
  return { bake: s.lightbake, march: s.lightmarch, bricks: s.bricks,
           quick: s.quicklight };
}

/** Raise unless `bytes` fit in one storage binding on `device`. */
function requireBinding(device, bytes, what) {
  const most = device.limits.maxStorageBufferBindingSize;
  if (bytes > most) {
    throw new Error(`${what} needs ${(bytes / 2 ** 20).toFixed(0)} MB in one ` +
                    `buffer, more than this GPU lets one buffer hold ` +
                    `(${(most / 2 ** 20).toFixed(0)} MB).`);
  }
}

/**
 * What fits when the air's buffer does not: the finest air grid (m) at
 * this margin, and the widest margin (m) at this grid, or null where none
 * does. The words a buffer may hold and the column's arguments as
 * airColumn takes them.
 */
export function airThatFits(mostWords, column) {
  const fits = (c) => {
    const g = airColumn(c).gridDims;
    return levelWords(c.levels ?? LEVELS) + 3 * g[0] * g[1] * g[2] <= mostWords;
  };
  let gridM = null;
  for (let g = Math.ceil(column.gridM ?? GRID_M); g < 1e6; g = Math.ceil(g * 1.05)) {
    if (fits({ ...column, gridM: g })) { gridM = g; break; }
  }
  let margin = null;
  if (!column.periodic) {
    let lo = 0;
    let hi = column.margin;
    if (fits({ ...column, margin: lo })) {
      while (hi - lo > 1) {
        const mid = 0.5 * (lo + hi);
        if (fits({ ...column, margin: mid })) lo = mid; else hi = mid;
      }
      margin = Math.floor(lo);
    }
  }
  return { gridM, margin };
}

export class LightBaker {
  /**
   * The bake's pipelines on `field` (a FieldOnDevice) and its majorant
   * grid, which is built here. `sources` is loadWitnessSources'.
   */
  static async create(field, sources, { cellVoxels = CELL_VOXELS } = {}) {
    const b = new LightBaker();
    const d = field.device;
    b.field = field;
    b.device = d;
    Object.assign(b, cellGeometry({ shape: field.shape, bmin: field.bmin,
                                    bmax: field.bmax, periodic: field.periodic,
                                    cellVoxels }));
    requireBinding(d, b.cells * 4, `${b.cells} cells`);
    const module = d.createShaderModule({
      label: "lightbake",
      code: specializeShader(sources.bake, formSwitches(fieldForm(field))),
    });
    const vis = GPUShaderStage.COMPUTE;
    const uni = { buffer: { type: "uniform" } };
    const rw = { buffer: { type: "storage" } };
    const ro = { buffer: { type: "read-only-storage" } };
    const layout = (label, entries) => d.createBindGroupLayout({
      label, entries: entries.map(([binding, kind]) =>
        ({ binding, visibility: vis, ...kind })),
    });
    b.paramsLayout = paramsLayout(sources.bake);
    b.layouts = {
      lb_step: layout("lb_step", [
        [0, uni], [1, rw], [2, rw], [3, rw], [4, rw], [5, rw], [6, rw], [7, ro],
        [8, { texture: { sampleType: "float", viewDimension: "2d" } }],
        [9, { sampler: { type: "filtering" } }], [17, rw]]),
      lb_pack: layout("lb_pack", [[2, rw], [3, rw], [16, rw]]),
      lb_fold: layout("lb_fold", [
        [0, uni], [3, rw], [4, rw], [5, rw], [6, rw], [10, rw], [11, rw],
        [12, rw], [13, rw]]),
    };
    b.pipelines = {};
    await Promise.all(Object.entries(b.layouts).map(async ([name, lay]) => {
      b.pipelines[name] = await d.createComputePipelineAsync({
        label: name,
        layout: d.createPipelineLayout({
          bindGroupLayouts: [field.layouts.scene, field.layouts.empty, lay] }),
        compute: { module, entryPoint: name },
      });
    }));
    b.paramsBuf = d.createBuffer({
      label: "lightbake-params", size: b.paramsLayout.nbytes,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    b.skySampler = d.createSampler({
      addressModeU: "repeat", addressModeV: "clamp-to-edge",
      magFilter: "linear", minFilter: "linear" });
    b.storageUsage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC |
                     GPUBufferUsage.COPY_DST;
    const bricks = await BrickBuilder.create(d, sources.bricks,
                                             fieldForm(field), field.layouts.scene);
    openAllocations(d);
    b.majorantBuf = d.createBuffer({ label: "lightbake-majorants",
                                     size: b.cells * 4, usage: b.storageUsage });
    field.writeUniforms(0.0, 90.0);         // the nest's box
    bricks.build(field.store, b.cellVoxels, b.majorantBuf, { scene: field });
    await closeAllocations(d, "the photon walk's majorant grid", b.cells * 4 * 3,
                           [b.paramsBuf, b.majorantBuf]);
    b._majorants = null;
    return b;
  }

  /** The majorant grid as the walk reads it, (cx, cy, cz) float32 in cell
   *  order: a majorant (m^-1), or minus the empty reach. */
  async majorants() {
    this._majorants ??= new Float32Array(await this._read(this.majorantBuf));
    return this._majorants;
  }

  cellVolumes() {
    return cellVolumes(this.field, this);
  }

  async _read(buffer, size = buffer.size) {
    const d = this.device;
    const staging = d.createBuffer({
      size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = d.createCommandEncoder();
    enc.copyBufferToBuffer(buffer, 0, staging, 0, size);
    d.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const copy = staging.getMappedRange().slice(0);
    staging.unmap();
    staging.destroy();
    return copy;
  }

  _group(name, resources) {
    const entries = Object.entries(resources).map(([b, res]) => ({
      binding: Number(b),
      resource: res instanceof GPUBuffer ? { buffer: res } : res,
    }));
    return this.device.createBindGroup({ label: name, layout: this.layouts[name],
                                         entries });
  }

  /**
   * Walk `photons` photons from the sun through the field and the air about
   * it, in `rounds` rounds of equal size, and return the flux they leave (a
   * BakedLight). `opts`:
   *   sunAzimuth, sunElevation — degrees (the sun above the horizon);
   *   air — witnessAir's description;
   *   margin — the clear air about an open field (m); a tiled one has none;
   *   phase — the phase package (pathtracer.loadPhasePackage): the droplets'
   *     table, and the ice's where the field has an ice fraction;
   *   sunIrradiance (SUN_IRRADIANCE), levelDz, levels, gridM, photons,
   *     rounds, seed, weightRoulette, sunHalfAngleDeg — as lightbake.py's
   *     bake;
   *   windSpeed — null for a black floor, else the sea at this wind (m/s at
   *     12.5 m, WIND_RANGE_M_S), the march's to draw at the same wind
   *     (BakedLight.requireFloor); the field must hold the wave tile
   *     (FieldOnDevice.setSurface);
   *   lanes — the most photons in flight at once (DEFAULT_LANES; fewer where
   *     the device's buffers are smaller, or one dispatch of them is over the
   *     budget): changes no photon;
   *   budgetS — a batch's time on the GPU (pathtracer.js's BUDGET_S);
   *   onProgress({ photons, total, round, seconds }) — after every batch;
   *   signal — an AbortSignal: stops after the batch in flight, and throws.
   */
  async bake(opts) {
    const {
      sunAzimuth, sunElevation, air, phase, margin: marginWanted = null,
      sunIrradiance = SUN_IRRADIANCE, levelDz = LEVEL_DZ, levels = LEVELS,
      gridM = GRID_M, photons = DEFAULT_PHOTONS, rounds = DEFAULT_ROUNDS,
      seed = 0, weightRoulette = 0.1, sunHalfAngleDeg = SUN_HALF_ANGLE_DEG,
      lanes: lanesWanted = DEFAULT_LANES, budgetS = BUDGET_S,
      windSpeed = null, onProgress = null, signal = null,
    } = opts;
    const f = this.field;
    const d = this.device;
    if (!air) {
      throw new Error("the photon density is computed in the air here: give " +
                      "air (witnessAir)");
    }
    if (!(Number.isInteger(rounds) && rounds >= 2)) {
      throw new Error("rounds is at least 2: the noise is their spread");
    }
    if (f.bmin[2] < 0) {
      throw new Error("the air stands on the floor at z = 0: the box must be " +
                      "above it");
    }
    if (!(sunElevation > 0)) {
      throw new Error("with air the sun must be above the horizon");
    }
    if (windSpeed !== null) {
      const [lo, hi] = WIND_RANGE_M_S;
      if (!(windSpeed >= lo && windSpeed <= hi)) {
        throw new Error(`the sea needs a wind speed from ${lo.toFixed(2)} to ` +
                        `${hi} m/s (WIND_RANGE_M_S); got ${windSpeed}`);
      }
    }
    let margin;
    if (f.periodic) {
      if (marginWanted !== null && marginWanted !== 0) {
        throw new Error("a tiled field has no margin");
      }
      margin = 0.0;
    } else {
      if (!(marginWanted >= 0)) {
        throw new Error("an open field in air needs margin, the clear air " +
                        "about it (m)");
      }
      margin = marginWanted;
    }
    if (!(levelDz > 0 && Number.isInteger(levels) && levels >= 1)) {
      throw new Error("levelDz > 0 and levels a whole number >= 1");
    }
    const e = Array.from(sunIrradiance);
    if (e.length !== 3 || !e.every((v) => Number.isFinite(v) && v >= 0)) {
      throw new Error("sunIrradiance is three finite non-negative numbers");
    }
    if (!(Number.isInteger(photons) && photons >= rounds && photons % rounds === 0)) {
      throw new Error(`photons (${photons}) must be a positive multiple of ` +
                      `rounds (${rounds})`);
    }
    if (photons / rounds > MAX_ROUND_PHOTONS || photons > 2 ** 32) {
      throw new Error(`at most ${MAX_ROUND_PHOTONS} photons a round and 2^32 in all`);
    }
    const hasIce = f.iceView !== null;
    const meta = phase.meta;
    const eRef = dot3(e, LUM);
    if (!(eRef > 0)) throw new Error("the sun's irradiance has no luminance");
    const columnArgs = { bmin: f.bmin, bmax: f.bmax, periodic: f.periodic, margin,
                         sunAzimuth, sunElevation, levelDz, levels, gridM };
    const col = airColumn(columnArgs);
    if (!(col.sunArea > 0)) throw new Error("the sun casts no shadow of the box");
    const gridCells = col.gridDims[0] * col.gridDims[1] * col.gridDims[2];
    const lw = levelWords(levels);
    const levelBytes = 4 * Math.max(lw + 3 * gridCells, 1);
    const most = d.limits.maxStorageBufferBindingSize;
    if (levelBytes > most) {
      const fit = airThatFits(Math.floor(most / 4), columnArgs);
      const ways = [];
      if (fit.gridM !== null) ways.push(`an air grid of ${fit.gridM} m or coarser (now ${gridM} m)`);
      if (fit.margin !== null) ways.push(`a margin of ${fit.margin} m or less (now ${margin.toFixed(0)} m)`);
      throw new Error(
        `The air's light needs ${(levelBytes / 2 ** 20).toFixed(0)} MB in one ` +
        `buffer: its grid is ${col.gridDims.join(" x ")} cells over a period ` +
        `of ${(col.period[0] / 1000).toFixed(1)} x ${(col.period[1] / 1000).toFixed(1)} km. ` +
        `This GPU lets one buffer hold ${(most / 2 ** 20).toFixed(0)} MB. ` +
        (ways.length ? `It fits with ${ways.join(", or with ")}.`
                     : "No air grid or margin makes it fit."));
    }
    const volumes = this.cellVolumes();
    const cellVolume = f.uneven ? volumes.reduce((a, v) => Math.max(a, v), 0)
                                : this.cellSize[0] * this.cellSize[1] * this.cellSize[2];
    const p = bakeParams(this.paramsLayout, {
      cellDims: this.cellDims, cellSize: this.cellSize, cells: this.cells,
      cellVoxels: this.cellVoxels, sunIrradiance: e,
      liquidCoalbedo: meta.liquid_coalbedo,
      iceCoalbedo: hasIce ? meta.ice_coalbedo : null, hasIce, seed,
      weightRoulette, sunHalfAngleDeg, skyArea: col.skyArea,
      sunArea: col.sunArea, air, margin, period: col.period,
      domainLo: col.domainLo, levelDz, levels, gridCell: col.gridCell,
      gridDims: col.gridDims, windSpeed,
    });
    const uniforms = f.writeUniforms(sunAzimuth, sunElevation);
    const scene = f.sceneGroup(null, f.uniformBuf, { surface: windSpeed !== null });
    const tables = phaseBufferOf(phase, ["liquid", hasIce ? "ice" : null]);

    const most32 = Math.floor(most / LANE_NBYTES / WORKGROUP) * WORKGROUP;
    const lanes = Math.max(WORKGROUP, Math.min(
      Math.ceil(lanesWanted / WORKGROUP) * WORKGROUP, most32, 65535 * WORKGROUP));
    // The walk's buffers, from here to its groups: what fails to fit ends
    // the walk (closeAllocations) before a batch is sent.
    const temporary = [];
    openAllocations(d);
    const make = (label, size, usage = this.storageUsage) => {
      const buf = d.createBuffer({ label, size, usage });
      temporary.push(buf);
      return buf;
    };
    const phaseBuf = make("lightbake-phase", tables.byteLength,
                          GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    d.queue.writeBuffer(phaseBuf, 0, tables);
    const laneBufs = [0, 1].map((k) => make(`lightbake-lanes-${k}`,
                                            lanes * LANE_NBYTES));
    const status = make("lightbake-status", STATUS_NBYTES);
    const statusRead = make("lightbake-status-read", STATUS_NBYTES,
                            GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    // A cell's three counters lie side by side in one of the three
    // (shader/lightbake.wgsl).
    const tally = [0, 1, 2].map((k) => make(`lightbake-tally-${k}`,
                                            Math.ceil(this.cells / 3) * 12));
    const sums = [0, 1, 2, 3].map((k) => make(`lightbake-sum-${k}`, this.cells * 4));
    const levelBuf = make("lightbake-level", levelBytes);
    const levelRead = make("lightbake-level-read", levelBytes,
                           GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    const stepGroups = laneBufs.map((buf) => this._group("lb_step", {
      0: { buffer: this.paramsBuf }, 1: this.majorantBuf, 2: buf, 3: status,
      4: tally[0], 5: tally[1], 6: tally[2], 7: phaseBuf,
      8: f.dummy2d.createView(), 9: this.skySampler, 17: levelBuf }));
    const packGroups = [0, 1].map((k) => this._group("lb_pack", {
      2: laneBufs[k], 3: status, 16: laneBufs[1 - k] }));
    const foldGroup = this._group("lb_fold", {
      0: { buffer: this.paramsBuf }, 3: status, 4: tally[0], 5: tally[1],
      6: tally[2], 10: sums[0], 11: sums[1], 12: sums[2], 13: sums[3] });
    await closeAllocations(d, "the photon walk's buffers",
                           temporary.reduce((t, buf) => t + buf.size, 0), temporary);

    const readStatus = async () => {
      await statusRead.mapAsync(GPUMapMode.READ);
      const words = new Uint32Array(statusRead.getMappedRange().slice(0));
      statusRead.unmap();
      return words;
    };
    const pass = (enc, name, group, count, times = 1) => {
      const cp = enc.beginComputePass();
      cp.setPipeline(this.pipelines[name]);
      cp.setBindGroup(0, scene);
      cp.setBindGroup(1, f.layouts.emptyGroup);
      cp.setBindGroup(2, group);
      for (let k = 0; k < times; k++) cp.dispatchWorkgroups(...count);
      cp.end();
    };
    const stopped = () => signal?.aborted;
    const stop = () => {
      throw signal.reason ?? new DOMException("computing the photon density was " +
                                              "stopped", "AbortError");
    };

    const perRound = photons / rounds;
    const area = col.sunArea;
    // Integers per weight metre: a cell at UNIT_HEADROOM times the
    // reference irradiance reaches UNIT_TARGET in a round (lightbake.py).
    let unit = UNIT_TARGET / (UNIT_HEADROOM * cellVolume * perRound / area);
    let levelUnit = UNIT_TARGET * LEVEL_COPIES / (perRound * LEVEL_HEADROOM_M);
    let gridUnit = UNIT_TARGET * Math.max(Math.floor(gridCells / Math.max(col.gridDims[2], 1)), 1) /
                   (perRound * LEVEL_HEADROOM_M);
    const units = [];
    const levelRows = [];
    const gridSum = new Float64Array(gridCells * 3);
    const gridSq = new Float64Array(gridCells);
    const stats = { lanes: 0, cellVoxels: this.cellVoxels, dispatches: 0,
                    events: 0, violations: 0, cut: 0, largestCounter: 0 };
    const batch = new BatchSize({ budgetS, lanesMost: lanes, workgroup: WORKGROUP,
                                  stepsMost: STEPS });
    const tStart = performance.now();
    const perCell = [Math.ceil(Math.min(this.cells, ROW) / WORKGROUP),
                     Math.ceil(this.cells / ROW), 1];
    try {
      let enc = d.createCommandEncoder();
      for (const buf of sums) enc.clearBuffer(buf);
      d.queue.submit([enc.finish()]);
      for (let r = 0; r < rounds; r++) {
        units.push(unit);
        batch.beginRound();
        let steps = batch.steps;
        const writeParams = () => {
          roundParams(this.paramsLayout, p, {
            perRound, first: r * perRound, unit, levelUnit, gridUnit, steps });
          d.queue.writeBuffer(this.paramsBuf, 0, p);
        };
        writeParams();
        let cur = 0;
        enc = d.createCommandEncoder();
        enc.clearBuffer(laneBufs[cur]);
        enc.clearBuffer(status);
        enc.clearBuffer(levelBuf);
        d.queue.submit([enc.finish()]);
        let begun = batch.lanes;        // the lanes that have had a dispatch
        let stepped = begun;            // and those that get the next
        let spareLanes = 0;
        let got = 0;
        while (got < perRound) {
          const t0 = performance.now();
          enc = d.createCommandEncoder({ label: "lightbake-batch" });
          pass(enc, "lb_step", stepGroups[cur],
               [Math.ceil(stepped / WORKGROUP), 1, 1], batch.dispatches);
          enc.copyBufferToBuffer(status, 0, statusRead, 0, STATUS_NBYTES);
          d.queue.submit([enc.finish()]);
          const words = await readStatus();
          const resting = words[S_DONE];
          got = words[S_FINISHED];
          stats.dispatches += batch.dispatches;
          stats.lanes = Math.max(stats.lanes, begun);
          const took = (performance.now() - t0) / 1000;
          onProgress?.({ photons: r * perRound + got, total: photons, round: r,
                         seconds: (performance.now() - tStart) / 1000 });
          if (stopped()) stop();
          // The size is not meant to change a photon, but on congestus the
          // result does depend on the dispatches a batch, so on when lanes
          // are packed; cause not found
          // (benchmarking/2026-12-17-browser-lighting/results.md).
          batch.took(took, resting === 0);
          if (resting === 0) stepped = begun = batch.lanes;
          if (batch.steps !== steps) {
            steps = batch.steps;
            writeParams();
          }
          const flying = begun + spareLanes - resting;
          if (got < perRound && stepped > PACK_FLOOR && flying <= PACK_SHARE * stepped) {
            d.queue.writeBuffer(status, 4 * S_PACKED, new Uint32Array([0]));
            enc = d.createCommandEncoder({ label: "lightbake-pack" });
            enc.clearBuffer(laneBufs[1 - cur]);
            pass(enc, "lb_pack", packGroups[cur], [Math.ceil(stepped / WORKGROUP), 1, 1]);
            enc.copyBufferToBuffer(status, 0, statusRead, 0, STATUS_NBYTES);
            d.queue.submit([enc.finish()]);
            const packed = (await readStatus())[S_PACKED];
            if (packed !== flying) {
              throw new Error(`packed ${packed} lanes where ${flying} were in flight`);
            }
            cur = 1 - cur;
            // Lanes past the packed ones are zero, LB_NEW: each finds the
            // tickets gone and rests.
            stepped = Math.ceil(packed / WORKGROUP) * WORKGROUP;
            spareLanes += stepped - packed;
          }
        }
        enc = d.createCommandEncoder({ label: "lightbake-fold" });
        pass(enc, "lb_fold", foldGroup, perCell);
        enc.copyBufferToBuffer(status, 0, statusRead, 0, STATUS_NBYTES);
        enc.copyBufferToBuffer(levelBuf, 0, levelRead, 0, levelBytes);
        d.queue.submit([enc.finish()]);
        const words = await readStatus();
        if (words[S_FOLDED] !== this.cells) {
          // A job the driver ends part-way is reported done.
          throw new Error(`${words[S_FOLDED]} of the ${this.cells} cells were folded ` +
                          `in round ${r} of the photon density (lightbake.wgsl ` +
                          "lb_fold); the result is void");
        }
        if (words[S_OVERFLOW]) {
          throw new Error(`${words[S_OVERFLOW]} tally counters wrapped in round ` +
                          `${r} of the photon density (unit ${unit.toPrecision(4)}); ` +
                          "the result is void");
        }
        stats.events += words[S_EVENTS_LOW] + words[S_EVENTS_HIGH] * 2 ** 32;
        stats.violations += words[S_VIOLATIONS];
        stats.cut += words[S_CUT];
        if (stats.cut > CUT_SHARE_MAX * photons) {
          throw new Error(`${stats.cut} of the sun's ${photons} photons were ` +
                          "still in flight after the most steps one may take " +
                          `(lightbake.wgsl LB_MAX_EVENTS), by round ${r}; ` +
                          "the result is void");
        }
        stats.largestCounter = Math.max(stats.largestCounter, words[S_LARGEST]);
        unit = rescaled(unit, words[S_LARGEST], false);
        await levelRead.mapAsync(GPUMapMode.READ);
        const both = new Uint32Array(levelRead.getMappedRange());
        const copyWords = lw / LEVEL_COPIES;
        const row = new Float64Array(copyWords);
        let top = 0;
        for (let k = 0; k < LEVEL_COPIES; k++) {
          for (let i = 0; i < copyWords; i++) {
            const v = both[k * copyWords + i];
            row[i] += v;
            if (v > top) top = v;
          }
        }
        for (let i = 0; i < copyWords; i++) row[i] /= levelUnit;
        levelRows.push(row);
        levelUnit = rescaled(levelUnit, top, true);
        top = 0;
        for (let i = 0; i < gridCells; i++) {
          let lum = 0;
          for (let c = 0; c < 3; c++) {
            const v = both[lw + 3 * i + c];
            if (v > top) top = v;
            const one = v / gridUnit;
            gridSum[3 * i + c] += one;
            lum += one * LUM[c];
          }
          gridSq[i] += lum * lum;
        }
        levelRead.unmap();
        gridUnit = rescaled(gridUnit, top, true);
      }
      const seconds = (performance.now() - tStart) / 1000;
      const sumWords = await Promise.all(sums.map(async (buf) =>
        new Float32Array(await this._read(buf))));
      const majorants = await this.majorants();
      const { flux, se } = cellFlux(sumWords, { rounds, eRef, area, perRound,
                                                volumes });
      // Which cells the walk read the cloud of (a majorant set). A loop: a
      // mapped Uint8Array.from over the box's cells (some 25 M over
      // congestus) takes seconds.
      const complete = new Uint8Array(majorants.length);
      for (let i = 0; i < majorants.length; i++) complete[i] = majorants[i] >= 0 ? 1 : 0;
      const perWeight = eRef * area / perRound;
      const prof = profileOf(levelRows, { levels, levelDz, perWeight,
                                          period: col.period });
      const clear = gridClear(f, this, majorants, {
        gridDims: col.gridDims, gridCell: col.gridCell, domainLo: col.domainLo,
        levelDz });
      const { grid, gridSe } = gridFlux(gridSum, gridSq, {
        rounds, clear, gridCell: col.gridCell, levelDz, perWeight,
        profile: prof.profile, gridDims: col.gridDims });
      return new BakedLight({
        sun: flux, sunSe: se,
        complete,
        cellVoxels: this.cellVoxels, cellDims: [...this.cellDims],
        shape: [...f.shape], bmin: [...f.bmin], bmax: [...f.bmax],
        periodic: f.periodic, field: f, sunAzimuth, sunElevation,
        sunHalfAngleDeg, sunIrradiance: e,
        phase: await describePhase(phase, hasIce),
        // The package's habit and roughness, as ice_name's.
        ice: hasIce ? [meta.ice.habit, meta.ice.roughness] : null,
        photons: { sun: photons },
        stats: { ...stats, rounds, seconds, units, seed, weightRoulette,
                 leaving: prof.leaving },
        air: { ...air }, windSpeed, margin, levelDz, profile: prof.profile,
        profileSe: prof.profileSe, profileRadiance: prof.profileRadiance,
        airGrid: grid, airGridSe: gridSe, airGridDims: [...col.gridDims],
        airGridCell: [...col.gridCell], airGridLo: [...col.domainLo],
        uniforms, params: p,
      });
    } finally {
      retireAfterSubmittedWork(d, ...temporary);
    }
  }

  destroy() {
    retireAfterSubmittedWork(this.device, this.majorantBuf, this.paramsBuf);
  }
}

/**
 * The flux of one bake and what it was made for: lightbake.py's BakedLight,
 * with camelCase names. Arrays are flat, in cell order ((x cy + y) cz + z),
 * three channels a cell where there are three. `field` is the
 * FieldOnDevice it was baked on: the browser keeps a light with its field,
 * and compares fields by identity where Python compares fingerprints.
 */
export class BakedLight {
  constructor(fields) {
    Object.assign(this, fields);
  }

  /** Raise unless this light was baked on `field` for this sun. */
  require(field, sunAzimuth, sunElevation) {
    if (field !== this.field) {
      throw new Error("this lighting was made for another field");
    }
    if (Math.abs(sunAzimuth - this.sunAzimuth) > 1e-6 ||
        Math.abs(sunElevation - this.sunElevation) > 1e-6) {
      throw new Error(`this lighting was made for the sun at azimuth ` +
                      `${this.sunAzimuth} deg, elevation ${this.sunElevation} deg; ` +
                      `asked for ${sunAzimuth}, ${sunElevation}`);
    }
  }

  /** Raise unless a march over the floor `windSpeed` (null black, else
   *  the sea's wind) may read this light: only the floor it was made over
   *  (lightbake.py require_floor). */
  requireFloor(windSpeed) {
    requireFloor(this.windSpeed, windSpeed);
  }

  /** The sun's flux (there is no sky table in the browser). */
  total() {
    return this.sun;
  }
}
