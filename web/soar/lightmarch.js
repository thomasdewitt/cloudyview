// witness's march in the browser: the twin of cloudyview/soar/lightmarch.py.
// The shader is the same file (shader/lightmarch/, whose params.wgsl says what
// each point gives off); this host hands it the same flux, tables and
// parameters as the Python host does for the same light and view.
// tests/app/test_witness_js.py holds the parameters and tables to Python's,
// and tests/renderer/test_witness_browser.py runs the two side by side.
//
// One LightMarcher serves every view of its light: building it uploads the
// light and computes the grid of the optical depth toward the sun and the
// even term's flux, which take longer than a view. As in the bake, the work
// is cut into submissions short enough for the page to stay alive, and
// none of that changes a pixel.
//
// The light it draws is one object whether it was computed in the page
// (marchLightOf of lightbake.js's BakedLight) or read from a file
// (lightfile.js parseLight): what the march's textures are made from, in
// the precision they hold it, and what it was made for. The quick light
// (quicklight.js) is the same object with its flux and its air's grid on the
// card already (fluxTex, gridTex), which the marcher then owns.
//
// A marcher's life is in two parts: what it keeps for every light of its field
// (OF_THE_FIELD: programs, the grid of the empty cells, the phase functions),
// and one light's. The light's grid of the optical depth toward the sun comes
// first (_begin), since the quick light is made from it, then the rest (take).
// Another light of the field, for another sun or haze, is made beside the one
// in use by a second marcher that shares the first part (beside).
//
// The floor is black, or the path tracer's sea at a wind (params'
// windSpeed). A light in air is drawn only over the floor it was made over
// (lightbake.js requireFloor): the sea's light is in its cloud and its air.

"use strict";

import { UNIFORM_NBYTES } from "./constants.js";
import { closeAllocations, openAllocations, retireAfterSubmittedWork } from "./gpu.js";
import { specializeShader } from "./shader.js";
import { structLayout } from "./structs.js";
import { fromHalf, toHalves } from "./half.js";
import { thinnest, uneven } from "./levels.js";
import { BrickBuilder } from "./bricks.js";
import { SEA_SKY, fillSeaSky, seaSkyParams } from "./seasky.js";
import { BUDGET_S, COX_MUNK, LUM, WIND_RANGE_M_S, phaseBufferOf } from "./pathtracer.js";
import { MU_BINS, PHI_BINS, cellGeometry, describePhase, dot3,
         requireFloor, sunDirection } from "./lightbake.js";

// lightmarch.py's constants, pinned to them by test.
export const STEP_VOXELS = 0.5;
export const TAU_DIVISOR = 2;
export const NEAR_VOXELS = 16.0;
export const SUB = 2;
export const CUTOFF = 3e-3;
// A ray in cloud is closed when what it carries is under this share of what
// its leg began with (lm.close_at; lightmarch/ray.wgsl, lm_ray).
export const CLOSE_AT = 3e-3;
// The march's settings a tier of soar chooses (constants.js
// QUALITY_PRESETS[tier].witness, beside its renderScale, rays and grid), by
// the names params() takes them under: the camera ray's step, the march
// toward the sun before the grid, the ray on from the sea's step (voxels),
// the angle a far step is at least as long as (degrees; 0: none), the share
// of its leg's light under which a ray in cloud is closed, the longest cells
// of the air, in optical depth and in height (AIR_DTAU, AIR_DZ), and how the
// sea's reflection is found (seasky.js SEA_MODES).
// witnessscreen.js hands exactly these to screenParams, and a still's
// metadata records them (viewer/commands.js).
export const MARCH_SETTINGS = Object.freeze(
  ["stepVoxels", "nearVoxels", "onStepVoxels", "lodDegrees", "closeAt",
   "airDtau", "airDz", "sea"]);
// The air's light is read once in every cell of the ray, of at most this
// optical depth and this height (m) for a ray with all of its light
// (lightmarch.py AIR_DTAU).
export const AIR_DTAU = 0.05;
export const AIR_DZ = 500.0;
// The most texels in x or y that a line to the sun may cross between two levels
// of the grid of the optical depth toward it: past that the grid takes twice the
// levels and half the texels one way (sunLines).
export const LINES_SHEAR = 3.0;
// The widest a 3D texture may be in every browser, which such a grid's texels
// past the sides of an open field must stay within (lightmarch.py).
export const TEXTURE_SIDE = 2048;
export const PERIODIC_MAX_RANGE_M = 4.0e5;
// The furthest a march goes toward the sun from each point (directTau, or
// nearVoxels), in voxels (the smallest side, or the thinnest level): a
// thread marches that far from every point of its view ray, so past a few
// thousand voxels it runs for seconds and can lose the device
// (lightmarch.py SUN_MARCH_MAX_VOXELS, sunPathVoxels).
export const SUN_MARCH_MAX_VOXELS = 2000;
// lm_capped (lightmarch/): CAPPED's counts, then word WRITTEN_WORD, the
// threads of lm_tau that wrote, and word EVEN_WRITTEN_WORD, lm_even's.
export const CAPPED_NBYTES = 32;
export const WRITTEN_WORD = 4;
export const EVEN_WRITTEN_WORD = 5;
export const CAPPED = ["lm_tau_to's march toward the sun",
                       "lm_ray's along the view ray",
                       "lm_up_fill's through the air above the grid"];
// The rows of the table of the air above the air's grid (lightmarch/grids.wgsl's
// lm_up_fill): vertical cosines (i / (UP_ROWS - 1))^2, close by the horizon.
export const UP_ROWS = 256;
export const BIN_POINTS = 8;
export const J_MU_NODES = MU_BINS + 1;
export const J_PHI_NODES = PHI_BINS + 1;
// The grid of the optical depth toward the sun: the texture the march binds
// as light_tau, which lm_tau fills a slab at a time through a buffer of
// packed halves (lightmarch/params.wgsl lm_tau_out), and the most that buffer may
// hold (bytes).
export const TAU_FORMAT = "r16float";
const TAU_TEXEL_BYTES = 2;
export const TAU_SLAB_BYTES = 64 << 20;
// A fill of the grid again (setTauDivisor: a tier, or a still, asks this
// field for another divisor) shares the card with the viewer's frames. Its
// slabs are sized to GRID_FILL_SLAB_S of the fill's own time on the card,
// and never so few planes that the rest would outlast GRID_FILL_PLAN_S at
// the pace the frames leave it (tauSlabPlanes): with the even term after
// it, the whole fill ends within GRID_FILL_DEADLINE_S, unless the frames
// queued ahead of each slab cost more than the slab's buffer of planes
// (TAU_SLAB_BYTES) can make up for.
export const GRID_FILL_SLAB_S = 0.012;
export const GRID_FILL_PLAN_S = 8;
export const GRID_FILL_DEADLINE_S = 10;
// The most of the card's own time a slab is sized to, whatever the plan
// (s): a driver ends a job that has run two seconds, and the fence after
// it returns as if the slab had been written. A card that cannot fill the
// grid in GRID_FILL_PLAN_S at this takes longer than the deadline. The
// Python host's SUBMIT_BUDGET_S.
export const GRID_FILL_JOB_S = 0.25;
const THROUGH = ["thinned", "scaled", "exact"];

/**
 * The planes the next slab of the grid's fill takes (LightMarcher._sunTau).
 * The last slab's `n` planes took `ownS` of the card's own time, after a
 * wait of `waitS` for the work queued ahead of it (the frames); `rest`
 * planes are left, `elapsedS` gone. Sized to `slabS` of the fill's own
 * time; where `planS` is given, never so few that the rest would outlast
 * it at this wait and this cost a plane: the rest's own time is perPlane x
 * rest whatever the slabs, and what is left over pays a wait of waitS for
 * each slab, so the slabs may be as many as that leaves room for, and no
 * more. Whichever asks for more, a slab is at most four times the last
 * (one slab's time is a rough sample of the next's) and at most `jobS` of
 * its own time: a plan the card cannot keep is given up, not met with one
 * slab of all the rest. Until 2026-12-19 it was: DYCOMS's full grid on an
 * integrated Radeon, 23 ms a plane and 640 planes, went in slabs of 204
 * planes, each ended by the driver at 2 s, and the page drew with a grid of
 * which 612 planes were never written.
 */
export function tauSlabPlanes({ n, ownS, waitS, rest, elapsedS, slabS, planS = null,
                                jobS = GRID_FILL_JOB_S }) {
  const perPlane = Math.max(ownS, 1e-4) / n;
  let planes = slabS / perPlane;
  if (planS !== null && rest > 0) {
    const spareS = planS - elapsedS - perPlane * rest;
    const rounds = waitS > 0 ? Math.floor(spareS / waitS) : Infinity;
    planes = Math.max(planes, rounds >= 1 ? Math.ceil(rest / rounds) : rest);
  }
  planes = Math.min(planes, 4 * n, jobS / perPlane);
  return Math.floor(Math.min(Math.max(planes, 1), 1024));
}

/** CPython's math.radians: the degrees times one constant, rounded once. */
const radians = (deg) => deg * (Math.PI / 180.0);

/** The directions of airScattered's table (lightmarch.air_nodes): the
 *  vertical cosines (J_MU_NODES) and the azimuths from the sun's
 *  (J_PHI_NODES). */
export function airNodes() {
  const mu = Array.from({ length: J_MU_NODES },
                        (_, i) => -1.0 + i * (2.0 / (J_MU_NODES - 1)));
  const phi = Array.from({ length: J_PHI_NODES },
                         (_, i) => i * (Math.PI / (J_PHI_NODES - 1)));
  mu[J_MU_NODES - 1] = 1.0;
  phi[J_PHI_NODES - 1] = Math.PI;
  return { mu, phi };
}

function direction(mu, phi) {
  const r = Math.sqrt(Math.max(1.0 - mu * mu, 0.0));
  return [r * Math.cos(phi), r * Math.sin(phi), mu];
}

// airKernel's tables, by phase function and points a bin: each is the
// same for every light, and a next sun for a case asks for the same ones.
const AIR_KERNELS = new Map();

/**
 * airScattered's kernel for one phase function: "molecules" (Rayleigh's),
 * or the haze's Henyey-Greenstein of asymmetry `phase`. For each of
 * airNodes' directions out and each of the profile's direction bins in,
 * the mean of the phase function over the bin's points x 2 sides x points
 * (Python's order), times the bin's solid angle; Float64Array of
 * (J_MU_NODES x J_PHI_NODES) x (MU_BINS x PHI_BINS). Kept once made.
 * Every sum is taken in lightmarch.air_scattered's order, so the kernel is
 * the same to the bit whichever call made it.
 */
function airKernel(phase, points) {
  const key = `${phase}|${points}`;
  const kept = AIR_KERNELS.get(key);
  if (kept) return kept;
  const nm = MU_BINS;
  const nf = PHI_BINS;
  const bins = nm * nf;
  const perBin = points * 2 * points;
  // Each bin's points as (x, y, z) triples, in Python's order.
  const inward = new Float64Array(bins * perBin * 3);
  let at = 0;
  for (let i = 0; i < nm; i++) {
    for (let j = 0; j < nf; j++) {
      for (let a = 0; a < points; a++) {
        const mu = (i + (a + 0.5) / points) * 2.0 / nm - 1.0;
        for (const side of [1.0, -1.0]) {
          for (let b = 0; b < points; b++) {
            const phi = side * ((j + (b + 0.5) / points) * Math.PI / nf);
            const [x, y, z] = direction(mu, phi);
            inward[at++] = x;
            inward[at++] = y;
            inward[at++] = z;
          }
        }
      }
    }
  }
  const { mu: outMu, phi: outPhi } = airNodes();
  const outs = [];
  for (const m of outMu) for (const f of outPhi) outs.push(direction(m, f));
  const solid = 4.0 * Math.PI / (nm * nf);
  const kernel = new Float64Array(outs.length * bins);
  // The phase functions with their constant parts taken once: the same
  // operations in the same order as written out per point.
  const rayleigh = 3.0 / (16.0 * Math.PI);
  const g = phase;
  const hgTop = 1.0 - g * g;
  const hgOne = 1.0 + g * g;
  const hgTwo = 2.0 * g;
  const hgFour = 4.0 * Math.PI;
  const molecules = phase === "molecules";
  if (!molecules && !Number.isFinite(g)) {
    throw new Error(`airKernel: the haze's asymmetry is ${phase}`);
  }
  outs.forEach(([w0, w1, w2], o) => {
    for (let b = 0; b < bins; b++) {
      let s = 0;
      const first = b * perBin * 3;
      const last = first + perBin * 3;
      if (molecules) {
        for (let k = first; k < last; k += 3) {
          const c = inward[k] * w0 + inward[k + 1] * w1 + inward[k + 2] * w2;
          s += rayleigh * (1.0 + c * c);
        }
      } else {
        for (let k = first; k < last; k += 3) {
          const c = inward[k] * w0 + inward[k + 1] * w1 + inward[k + 2] * w2;
          s += hgTop / (hgFour * Math.max(hgOne - hgTwo * c, 1e-12) ** 1.5);
        }
      }
      kernel[o * bins + b] = s / perBin * solid;
    }
  });
  AIR_KERNELS.set(key, kernel);
  return kernel;
}

/**
 * J, the light the air scatters per unit of its extinction, from the bake's
 * profile by direction (`radiance`, levels x MU_BINS x PHI_BINS x 3): the
 * twin of lightmarch.air_scattered. Returns [molecules, haze], each a
 * Float64Array of levels x J_MU_NODES x J_PHI_NODES x 3.
 */
export function airScattered(radiance, levels, hazeG, points = BIN_POINTS) {
  const nm = MU_BINS;
  const nf = PHI_BINS;
  if (radiance.length !== levels * nm * nf * 3) {
    throw new Error(`the profile's radiance is (levels, ${nm}, ${nf}, 3); got ` +
                    `${radiance.length} values for ${levels} levels`);
  }
  const bins = nm * nf;
  const nOut = J_MU_NODES * J_PHI_NODES;
  const tables = [];
  for (const kernel of [airKernel("molecules", points), airKernel(hazeG, points)]) {
    const j = new Float64Array(levels * nOut * 3);
    for (let l = 0; l < levels; l++) {
      for (let o = 0; o < nOut; o++) {
        let r = 0, gr = 0, bl = 0;
        for (let b = 0; b < bins; b++) {
          const k = kernel[o * bins + b];
          const at = (l * bins + b) * 3;
          r += k * radiance[at];
          gr += k * radiance[at + 1];
          bl += k * radiance[at + 2];
        }
        const out = (l * nOut + o) * 3;
        j[out] = r;
        j[out + 1] = gr;
        j[out + 2] = bl;
      }
    }
    tables.push(j);
  }
  return tables;
}

/** The longest path toward the sun through the field, in voxels (the
 *  smallest side, or the thinnest level): through the box's height at the
 *  sun's elevation where it tiles, up to the furthest a ray there goes
 *  (PERIODIC_MAX_RANGE_M); otherwise the box's longest chord along the sun
 *  (LightMarcher.sun_path_voxels). */
export function sunPathVoxels({ bmin, bmax, periodic, sunAzimuth, sunElevation,
                                stepVoxel, zLevels = null }) {
  const ext = [0, 1, 2].map((k) => bmax[k] - bmin[k]);
  const d = sunDirection(sunAzimuth, sunElevation).map(Math.abs);
  let path;
  if (periodic) {
    path = d[2] * PERIODIC_MAX_RANGE_M <= ext[2] ? PERIODIC_MAX_RANGE_M : ext[2] / d[2];
  } else {
    path = Math.min(...[0, 1, 2].filter((k) => d[k] > 1e-12).map((k) => ext[k] / d[k]));
  }
  const voxel = zLevels ? Math.min(stepVoxel, thinnest(zLevels)) : stepVoxel;
  return path / voxel;
}

/**
 * How the grid of the optical depth toward the sun lies where it is of lines to
 * the sun (lm_tau_lines): { shear, the texels a line goes in x and y toward the
 * sun per metre of height; ring, the grid's texels in x and y; past, those of
 * them past each side of a field that is not tiled; levels }. Under a sun so low
 * that a line crosses more than LINES_SHEAR texels between two of the grid's
 * levels, across which the grid is read as if even, it has half the texels along
 * the side of the box the sun is more along and twice the levels, over again
 * until a line does not. null where the grid is to be of places (lm_tau): where
 * one of lines would not fit a texture (lightmarch.py's sun_lines).
 */
export function sunLines({ shape, bmin, bmax, periodic, zLevels = null, tauDivisor,
                           sunAzimuth, sunElevation }) {
  const toward = sunDirection(sunAzimuth, sunElevation);
  if (toward[2] <= 0) return null;
  const ext = bmax.map((v, k) => v - bmin[k]);
  const texels = shape.map((n) => Math.ceil(n / tauDivisor));
  // The furthest apart two of the field's levels are.
  let level = ext[2] / shape[2];
  if (zLevels) {
    level = 0;
    for (let i = 1; i < zLevels.length; i++) {
      level = Math.max(level, zLevels[i] - zLevels[i - 1]);
    }
  }
  let shear;
  let crossed;
  for (;;) {
    shear = [0, 1].map((k) => toward[k] / toward[2] * texels[k] / ext[k]);
    crossed = shear.map((s) => Math.abs(s) * level * shape[2] / texels[2]);
    if (Math.max(...crossed) <= LINES_SHEAR) break;
    const along = crossed[0] >= crossed[1] ? 0 : 1;
    texels[along] = Math.ceil(texels[along] / 2);
    texels[2] *= 2;
    if (texels[2] > TEXTURE_SIDE) return null;
  }
  const past = periodic ? 0 : 1 + Math.ceil(Math.max(...crossed));
  const ring = [texels[0] + 2 * past, texels[1] + 2 * past];
  if (past && Math.max(...ring) > TEXTURE_SIDE) return null;
  return { shear, ring, past, levels: texels[2] };
}

/** sunLines' answer as LmParams and QlParams hold it (volume.wgsl's SunLines):
 *  nothing for a grid of places, whose levels are left at none. */
export function sunLinesParams(lines) {
  return lines === null ? {} : { tau_shear: lines.shear, tau_ring: lines.ring,
                                 tau_past: lines.past, tau_levels: lines.levels };
}

/** Raise where a march toward the sun from each point would go past
 *  SUN_MARCH_MAX_VOXELS: all the way (directTau), or nearVoxels where the
 *  field's longest path toward the sun is longer. */
export function requireSunMarchBound(reach, { directTau, nearVoxels }) {
  const marched = directTau ? reach : Math.min(nearVoxels, reach);
  if (marched > SUN_MARCH_MAX_VOXELS) {
    throw new Error(
      `this would march ${marched.toFixed(0)} voxels toward the sun from each ` +
      `point (the longest path toward the sun in this field is ` +
      `${reach.toFixed(0)}), over SUN_MARCH_MAX_VOXELS ` +
      `(${SUN_MARCH_MAX_VOXELS}): one thread could run for seconds and lose ` +
      "the device. March nearVoxels = 128 and read the rest from the grid " +
      "at full resolution (LightMarcher.create(..., { tauDivisor: 1 })) instead");
  }
}

/** lm_tau_to's cap (LightMarcher._tau_steps): more steps than the longest
 *  path toward the sun in the field needs. */
export function tauSteps({ bmin, bmax, periodic, sunElevation, stepVoxel,
                           stepVoxels, cellSize, cellVoxels, zLevels = null }) {
  const ext = [0, 1, 2].map((k) => bmax[k] - bmin[k]);
  let path;
  if (periodic) {
    const mu = Math.sin(radians(sunElevation));
    path = mu * PERIODIC_MAX_RANGE_M <= ext[2] ? PERIODIC_MAX_RANGE_M : ext[2] / mu;
  } else {
    path = Math.sqrt(ext[0] * ext[0] + ext[1] * ext[1] + ext[2] * ext[2]);
  }
  let step = stepVoxels * stepVoxel;
  let cell = Math.min(...cellSize);
  if (zLevels) {
    const thin = thinnest(zLevels);
    step *= Math.min(1.0, thin / stepVoxel);
    cell = Math.min(cell, cellVoxels * thin);
  }
  return Math.ceil(path / step) + 3 * Math.ceil(path / cell) + 64;
}

/**
 * One pass of lm_screen into `colorAttachments`: `pipeline` a
 * LightMarcher.screenPipeline's, `groups` its three bind groups (the scene's,
 * the empty one, screenGroup's). `band` null draws the whole picture; {
 * width, runs }, each run { y, rows }, draws those rows of a picture `width`
 * wide and no others, each run under a scissor (bands.js). A pixel's ray
 * does not depend on the scissor, so a picture's bands, the first clearing
 * the attachments and the rest loading them, are the picture drawn whole,
 * to the bit.
 */
export function encodeScreen(encoder, colorAttachments, pipeline, groups, band = null) {
  const pass = encoder.beginRenderPass({ label: "witness", colorAttachments });
  pass.setPipeline(pipeline);
  groups.forEach((group, k) => pass.setBindGroup(k, group));
  if (band === null) {
    pass.draw(3);
  } else {
    for (const { y, rows } of band.runs) {
      pass.setScissorRect(0, y, band.width, rows);
      pass.draw(3);
    }
  }
  pass.end();
}

/** Where LmParams' members sit (structs.js Layout), from the march's module. */
export function paramsLayout(source) {
  return structLayout(source, "LmParams");
}

/**
 * LmParams (shader/lightmarch/params.wgsl), laid out by `layout`
 * (paramsLayout): the twin of lightmarch.py's march_params, argument for
 * argument (camelCase), every one a plain number or array. row_base and
 * col_base, the first row (or plane) and the first column of a dispatch, are
 * left for the host to set before each one.
 * `peakShare` is the phase package's (Python takes scattering.PEAK_SHARE).
 * `onStepVoxels` the ray on from the sea's step (null: stepVoxels's);
 * `lodDegrees` the angle a step is at least as long as, seen from the
 * camera (0: the same step at every distance); `closeAt` the share of its
 * leg's light below which a ray in cloud is closed.
 * `sea` is null for the black floor, or { windSpeed, fov, down } (m/s;
 * degrees; in air, seaDown's light into the water, else null);
 * `air` null, or { desc, levelDz, levels, airDtau, airDz, gridTop, grid }:
 * gridTop the top of the air's grid above the floor (m), whether or not the
 * march reads the grid, and `grid` null or the air grid's { lo, cell, dims }.
 * With air, `skyOn` says that lm_sky holds the table of the air above the
 * grid's top (lm_up_fill); the browser has no other sky. `seaSky` null, or
 * what lm_meet_sea takes from the sea's sky and how the table lies
 * (seasky.js seaSkyParams). `tauLines` is sunLines'.
 */
export function marchParams(layout, {
  size, sub, seed, cellDims, cellSize, cellVoxels, tauDivisor, stepVoxel,
  stepVoxels, nearVoxels, tauSteps, sunIrradiance, sunHalfAngleDeg, skyOn,
  liquidCoalbedo, liquidAsymmetry, iceCoalbedo, iceAsymmetry, hasIce, through,
  sunDisc, directTau, beamThinned, evenGain, firstGain, peakShare, sea = null,
  air = null, onStepVoxels = null, lodDegrees = 0, closeAt = CLOSE_AT,
  seaSky = null, tauLines = null,
}) {
  const v = {};
  v.image_size = size;
  v.sub = sub;
  v.cell_dims = cellDims;
  v.seed = seed;
  v.cell_size = cellSize;
  v.step = stepVoxels * stepVoxel;
  v.on_step = (onStepVoxels === null ? stepVoxels : onStepVoxels) * stepVoxel;
  v.lod_tan = Math.tan(radians(lodDegrees));
  if (!(closeAt > 0 && closeAt < 1)) {
    throw new Error(`closeAt is a share between 0 and 1; got ${closeAt}`);
  }
  v.close_at = closeAt;
  if (seaSky !== null) Object.assign(v, seaSky);
  v.sun_irradiance = sunIrradiance;
  v.flux_scale = dot3(sunIrradiance, LUM);
  v.liquid_albedo = Array.from(liquidCoalbedo, (c) => 1.0 - c);
  v.has_ice = hasIce ? 1 : 0;
  if (iceCoalbedo !== null) {
    v.ice_albedo = Array.from(iceCoalbedo, (c) => 1.0 - c);
    v.ice_g = iceAsymmetry;
  }
  v.through = through;
  v.liquid_g = liquidAsymmetry;
  v.sun_disc = sunDisc ? 1 : 0;
  v.sky_on = skyOn ? 1 : 0;
  v.sun_one_minus_cos = 2.0 * Math.sin(0.5 * radians(sunHalfAngleDeg)) ** 2;
  v.cutoff = CUTOFF;
  v.even_gain = evenGain;
  v.first_gain = firstGain;
  v.direct_tau = directTau ? 1 : 0;
  v.beam_thinned = beamThinned ? 1 : 0;
  v.peak_share = peakShare;
  v.tau_per_cell = Math.floor(cellVoxels / tauDivisor);
  v.cell_voxels = cellVoxels;
  v.near_m = nearVoxels * stepVoxel;
  v.tau_steps = tauSteps;
  Object.assign(v, sunLinesParams(tauLines));
  if (sea !== null) {
    // The sea, as the path tracer takes it (pathtracer.js pathParams).
    v.sea_alpha2 = COX_MUNK[0] + COX_MUNK[1] * sea.windSpeed;
    v.pixel_angle = 2.0 * Math.tan(0.5 * radians(sea.fov)) / size[0];
    v.sea_on = 1;
    if (sea.down === undefined) throw new Error("the sea's light into the water: give sea.down");
    if ((sea.down === null) !== (air === null)) {
      throw new Error("the sea's light into the water comes with air, and only then");
    }
    if (sea.down !== null) v.sea_down = sea.down;
  }
  if (air !== null) {
    const desc = air.desc;
    v.rayleigh = desc.rayleigh;
    v.rayleigh_height = desc.rayleigh_height;
    v.haze_albedo = desc.haze_albedo;
    v.haze = desc.haze;
    v.haze_height = desc.haze_height;
    v.haze_g = desc.haze_g;
    v.air_on = 1;
    v.level_dz = air.levelDz;
    v.levels = air.levels;
    v.air_dtau = air.airDtau;
    v.air_dz = air.airDz;
    v.grid_top = air.gridTop;
    const grid = air.grid;
    if (grid !== null) {
      v.grid_lo = grid.lo;
      v.grid_extent = [grid.cell[0] * grid.dims[0], grid.cell[1] * grid.dims[1]];
      v.grid_on = 1;
    }
  }
  return layout.pack(v);
}

/** A light's floor as its file's header says it (lightfile.py floor_of):
 *  { kind: "black" }, or { kind: "sea", wind_speed } (m/s). */
export function floorOf(windSpeed) {
  return windSpeed === null ? { kind: "black" }
                            : { kind: "sea", wind_speed: windSpeed };
}

/** The wind of a light's floor: null for black, else the sea's (m/s). */
export function floorWind(floor) {
  if (floor?.kind === "black") return null;
  if (floor?.kind === "sea" && Number.isFinite(floor.wind_speed)) return floor.wind_speed;
  throw new Error(`this lighting was made over ${JSON.stringify(floor)}, which ` +
                  "witness does not know");
}

// The water's refractive index (transport.wgsl's MC_WATER_N), and the
// points per bin of the vertical cosine in seaDown's integral.
export const WATER_N = 1.34;
export const SEA_DOWN_POINTS = 64;

/** transport.wgsl's mc_fresnel in float64, lightmarch.fresnel's twin: the
 *  share of unpolarised light a facet reflects, met at the angle whose
 *  cosine is c, from air into index n. */
export function fresnel(c, n = WATER_N) {
  c = Math.min(Math.max(c, 0.0), 1.0);
  const t = Math.sqrt(Math.max(1.0 - (1.0 - c * c) / (n * n), 0.0));
  const s = (c - n * t) / (c + n * t);
  const p = (n * c - t) / (n * c + t);
  return 0.5 * (s * s + p * p);
}

/** numpy's sum of a row of up to 128 float64 values (its pairwise sum's
 *  base case: eight running sums, then added in pairs). */
function rowSum(a) {
  if (a.length > 128) throw new Error("rowSum: at most 128 values");
  if (a.length < 8) return a.reduce((t, v) => t + v, 0.0);
  const r = Array.from(a.subarray(0, 8));
  const whole = a.length - (a.length % 8);
  for (let i = 8; i < whole; i += 8) {
    for (let j = 0; j < 8; j++) r[j] += a[i + j];
  }
  let s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
  for (let i = whole; i < a.length; i++) s += a[i];
  return s;
}

/** seaDown's weight per bin of the vertical cosine (a Float64Array of
 *  `muBins`), lightmarch.sea_down_weights' twin: the share the surface lets
 *  through, 1 - fresnel, times the cosine, for light travelling down (none
 *  for light going up), each averaged over SEA_DOWN_POINTS points evenly
 *  within its bin of [-1, 1]. */
export function seaDownWeights(muBins) {
  // numpy's linspace(-1, 1, muBins + 1).
  const step = 2.0 / muBins;
  const edge = (i) => (i === muBins ? 1.0 : i * step + -1.0);
  const w = new Float64Array(muBins);
  const row = new Float64Array(SEA_DOWN_POINTS);
  for (let i = 0; i < muBins; i++) {
    const lo = edge(i);
    const width = edge(i + 1) - lo;
    for (let k = 0; k < SEA_DOWN_POINTS; k++) {
      const mu = lo + width * ((k + 0.5) / SEA_DOWN_POINTS);
      row[k] = mu < 0.0 ? (1.0 - fresnel(-mu)) * -mu : 0.0;
    }
    w[i] = rowSum(row) / SEA_DOWN_POINTS;
  }
  return w;
}

/**
 * The diffuse light that goes into the water, per channel ([r, g, b], in
 * float64), lightmarch.sea_down's twin: the bake's profile by direction at
 * its lowest level (`radiance`, as airScattered takes it) times
 * seaDownWeights, summed over the bins, each of solid angle
 * 4 pi / (MU_BINS x PHI_BINS) (lightmarch/params.wgsl's LmParams.sea_down). The
 * profile holds no unscattered beam: the sun's is lm_meet_sea's own.
 */
export function seaDown(radiance) {
  const nm = MU_BINS;
  const nf = PHI_BINS;
  const w = seaDownWeights(nm);
  const solid = 4.0 * Math.PI / (nm * nf);
  const out = [0.0, 0.0, 0.0];
  for (let m = 0; m < nm; m++) {
    for (let f = 0; f < nf; f++) {
      const at = (m * nf + f) * 3;
      for (let c = 0; c < 3; c++) out[c] += radiance[at + c] * w[m];
    }
  }
  return out.map((v) => v * solid);
}

/** Halves (a Uint16Array) of `values`, as numpy's astype(float16). */
const halves = toHalves;

/**
 * The march's light (the head of this file) of a light computed in the
 * page, `light` a BakedLight: its flux over the sun's luminance, J and the
 * air's grid in half precision, as LightMarcher (lightmarch.py) makes them.
 */
export function marchLightOf(light) {
  if (!light.air) throw new Error("this light was computed without air");
  const levels = light.profile.length / 3;
  const scale32 = Math.fround(dot3(light.sunIrradiance, LUM));
  // In the sun's own precision, as numpy divides it, then to halves.
  const sun = light.total();
  const perSun = new Float32Array(sun.length);
  for (let i = 0; i < sun.length; i++) perSun[i] = sun[i] / scale32;
  const flux = halves(perSun);
  const [jm, jh] = airScattered(light.profileRadiance, levels, light.air.haze_g);
  const j = new Float64Array(jm.length + jh.length);
  j.set(jm, 0);
  j.set(jh, jm.length);
  // The grid as (level, y, x) texels.
  const [gx, gy, gz] = light.airGridDims;
  const grid = new Float32Array(gx * gy * gz * 3);
  for (let x = 0; x < gx; x++) {
    for (let y = 0; y < gy; y++) {
      for (let z = 0; z < gz; z++) {
        const from = ((x * gy + y) * gz + z) * 3;
        const to = ((z * gy + y) * gx + x) * 3;
        grid[to] = light.airGrid[from];
        grid[to + 1] = light.airGrid[from + 1];
        grid[to + 2] = light.airGrid[from + 2];
      }
    }
  }
  return {
    header: null, field: light.field,
    shape: light.shape, bmin: light.bmin, bmax: light.bmax,
    periodic: light.periodic, zLevels: light.field.zLevels,
    hasIce: light.ice !== null, demo: null, floor: floorOf(light.windSpeed),
    sunAzimuth: light.sunAzimuth, sunElevation: light.sunElevation,
    sunHalfAngleDeg: light.sunHalfAngleDeg, sunIrradiance: light.sunIrradiance,
    cellVoxels: light.cellVoxels, cellDims: light.cellDims, phase: light.phase,
    ice: light.ice, air: light.air, margin: light.margin,
    levelDz: light.levelDz, levels,
    airGridDims: light.airGridDims, airGridCell: light.airGridCell,
    airGridLo: light.airGridLo, photons: light.photons.sun, rounds: light.stats.rounds,
    seed: light.stats.seed, seaDown: seaDown(light.profileRadiance),
    flux, j: halves(j), grid: halves(grid), profile: Float32Array.from(light.profile),
  };
}

/** A 3D rgba16float texture of `texels` (halves, three a texel in the
 *  texture's order), of width `w`, height `h` and depth `depth`. */
function halfTexture(device, label, texels, [w, h, depth]) {
  const n = w * h * depth;
  if (texels.length !== 3 * n) {
    throw new Error(`${label}: ${texels.length} halves for ${n} texels of three`);
  }
  const rgba = new Uint16Array(4 * n);
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < 3; c++) {
      const v = texels[3 * i + c];
      if ((v & 0x7c00) === 0x7c00) throw new Error(`${label} overflows half precision`);
      rgba[4 * i + c] = v;
    }
  }
  const tex = device.createTexture({
    label, size: [w, h, depth], dimension: "3d", format: "rgba16float",
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
  device.queue.writeTexture({ texture: tex }, rgba,
                            { bytesPerRow: w * 8, rowsPerImage: h },
                            [w, h, depth]);
  return tex;
}

/** Raise unless the march's light `light` was made for `field` (a
 *  FieldOnDevice): the field itself for a light computed in the page, its
 *  shape, box, tiling, levels and ice for one from a file. */
export function requireField(light, field) {
  if (light.field) {
    if (light.field !== field) throw new Error("this lighting is another field's");
    return;
  }
  const same = (a, b) => a.length === b.length && a.every((x, k) => x === b[k]);
  // A field on the device keeps its levels' heights only where they are
  // uneven (FieldOnDevice); a light file has the heights its demo names,
  // even ones too. Even heights are the box's own, compared here by the box.
  const z = field.zLevels ? Array.from(field.zLevels) : null;
  const zl = uneven(light.zLevels) ? Array.from(light.zLevels) : null;
  if (!same(light.shape, field.shape) || !same(light.bmin, field.bmin) ||
      !same(light.bmax, field.bmax) || light.periodic !== field.periodic ||
      light.hasIce !== (field.iceView !== null) ||
      (z === null) !== (zl === null) || (z && !same(z, zl))) {
    throw new Error("this lighting was made for another field (its shape, box, " +
                    "tiling, levels or ice differ)");
  }
}

/** What a marcher keeps whatever light its field is in, and shares with the
 *  marchers made beside it. */
const OF_THE_FIELD = [
  "field", "device", "sources", "paramsLayout", "geom", "hasIce", "meta", "phase",
  "hopsTex", "layout", "seaSkyLayout", "evenLayout", "tauLayout",
  "upLayout", "pipeline", "evenPipeline", "tauPipeline", "linesPipeline", "upPipeline",
  "seaSkyPipeline", "phaseBuf", "fluxSampler", "skySampler", "airSampler",
  "gridSampler", "_screen", "_screenLayoutHeld"];

export class LightMarcher {
  /** The word of lm_capped that a fill's texels are counted in. */
  static TEXELS_WORD = EVEN_WRITTEN_WORD;

  /**
   * The march's pipelines for one light on `field` (a FieldOnDevice),
   * its flux and air on the GPU, its majorant grid and its grids. `light`
   * is the march's light (the head of this file); `sources`
   * loadWitnessSources'; `phase` the phase package the light was made
   * with, whose disc averages must be for the light's sun. `tauDivisor` is
   * voxels per texel side of the grid of the optical depth toward the sun;
   * `majorantBuf`, the field's majorants at the light's cells when they are
   * on the GPU already (a LightBaker's), else they are built here; only the
   * making reads them, for how far a ray may hop.
   * onProgress(share) after every slab of that grid, the one long wait
   * here, and longer the lower the sun; what it throws ends the making.
   * With `lit` false the light is an outline (quicklight.js) with nothing in
   * it yet: the marcher has its grid, and draws once it takes the light.
   */
  static async create(field, light, sources, phase, opts = {}) {
    const m = new LightMarcher();
    try {
      return await m._make(field, light, sources, phase, opts);
    } catch (err) {
      // What was made before the failure, the graphics card's memory above
      // all, is let go now rather than at the garbage collector's leisure.
      m.destroy();
      throw err;
    }
  }

  /**
   * A marcher of the same field for another `light`, made as create makes it
   * but sharing what this one keeps for the field. The two stand side by side
   * until the caller lets one go, and the last one lets go of what they share:
   * destroy({ field: false }) for the other.
   */
  async beside(light, { tauDivisor = this.tauDivisor, onProgress = null,
                        lit = true, ...pace } = {}) {
    if (light.phase !== this.phase) {
      throw new Error("this lighting was made with another phase package");
    }
    const m = new LightMarcher();
    for (const k of OF_THE_FIELD) m[k] = this[k];
    try {
      await m._begin(light, tauDivisor, { onProgress, ...pace });
      if (lit) await m.take(light);
      return m;
    } catch (err) {
      m.destroy({ field: false });
      throw err;
    }
  }

  /** create's work, on a marcher of its own. */
  async _make(field, light, sources, phase,
              { tauDivisor = TAU_DIVISOR, majorantBuf = null,
                onProgress = null, lit = true } = {}) {
    const m = this;
    const f = field;
    const d = f.device;
    m.field = f;
    m.device = d;
    m.sources = sources;
    m.paramsLayout = paramsLayout(sources.march);
    const geom = cellGeometry({ shape: f.shape, bmin: f.bmin, bmax: f.bmax,
                                periodic: f.periodic, cellVoxels: light.cellVoxels });
    m.geom = geom;
    const meta = phase.meta;
    if (await describePhase(phase, f.iceView !== null) !== light.phase) {
      throw new Error("this phase package is not the one the lighting was made with");
    }
    m.phase = light.phase;
    m.hasIce = f.iceView !== null;
    m.meta = meta;
    const bricks = await BrickBuilder.create(d, sources.bricks,
                                             { periodic: f.periodic });
    openAllocations(d);
    // The majorants are wanted only for how far a ray may hop.
    const ownsMajorants = majorantBuf === null;
    if (ownsMajorants) {
      majorantBuf = d.createBuffer({
        label: "witness-majorants", size: geom.cells * 4,
        usage: GPUBufferUsage.STORAGE });
      bricks.build(f.store, geom.cellVoxels, majorantBuf);
    }
    m.hopsTex = bricks.hops(majorantBuf, geom.cellDims);
    if (ownsMajorants) retireAfterSubmittedWork(d, majorantBuf);
    await closeAllocations(d, "witness's grid of the empty cells", geom.cells * 4 * 4,
                           m.hopsTex);
    const module = d.createShaderModule({
      label: "lightmarch",
      code: specializeShader(sources.march, { periodic: f.periodic, nested: false,
                                              lightCache: false,
                                              unevenLevels: f.uneven,
                                              fieldBricks: f.store.bricks }),
    });
    const vis = GPUShaderStage.COMPUTE;
    const entry = (binding, kind) => ({ binding, visibility: vis, ...kind });
    const uni = { buffer: { type: "uniform" } };
    const ro = { buffer: { type: "read-only-storage" } };
    const rw = { buffer: { type: "storage" } };
    const tex3d = { texture: { sampleType: "float", viewDimension: "3d" } };
    const hops = { texture: { sampleType: "uint", viewDimension: "3d" } };
    const samp = { sampler: { type: "filtering" } };
    const store = { storageTexture: { access: "write-only", format: "rgba16float",
                                      viewDimension: "3d" } };
    // What lm_ray reads (marchEntries), then what each program writes.
    const ray = [
      entry(0, uni), entry(1, tex3d), entry(2, samp), entry(3, ro), entry(4, hops),
      entry(5, { texture: { sampleType: "float", viewDimension: "2d" } }),
      entry(6, samp), entry(10, ro), entry(11, tex3d),
      entry(12, samp), entry(13, tex3d), entry(14, samp), entry(15, rw)];
    m.layout = d.createBindGroupLayout({ label: "lm_pixel", entries: [
      ...ray, entry(7, rw), entry(17, tex3d)] });
    m.seaSkyLayout = d.createBindGroupLayout({ label: "lm_sea_sky_fill",
                                               entries: [...ray, entry(18, store)] });
    m.evenLayout = d.createBindGroupLayout({ label: "lm_even", entries: [
      entry(0, uni), entry(1, tex3d), entry(8, store), entry(15, rw)] });
    m.tauLayout = d.createBindGroupLayout({ label: "lm_tau", entries: [
      entry(0, uni), entry(4, hops), entry(9, rw), entry(15, rw)] });
    m.upLayout = d.createBindGroupLayout({ label: "lm_up_fill", entries: [
      entry(0, uni), entry(11, tex3d), entry(12, samp), entry(15, rw),
      entry(16, { storageTexture: { access: "write-only", format: "rgba16float",
                                    viewDimension: "2d" } })] });
    const pipeline = (entryPoint, lay) => d.createComputePipelineAsync({
      label: entryPoint,
      layout: d.createPipelineLayout({
        bindGroupLayouts: [f.layouts.scene, f.layouts.empty, lay] }),
      compute: { module, entryPoint },
    });
    [m.pipeline, m.evenPipeline, m.tauPipeline, m.linesPipeline, m.upPipeline,
     m.seaSkyPipeline] = await Promise.all([
      pipeline("lm_pixel", m.layout), pipeline("lm_even", m.evenLayout),
      pipeline("lm_tau", m.tauLayout), pipeline("lm_tau_lines", m.tauLayout),
      pipeline("lm_up_fill", m.upLayout),
      pipeline("lm_sea_sky_fill", m.seaSkyLayout)]);
    const wrap = f.periodic ? "repeat" : "clamp-to-edge";
    m.fluxSampler = d.createSampler({
      addressModeU: "clamp-to-edge", addressModeV: wrap, addressModeW: wrap,
      magFilter: "linear", minFilter: "linear" });
    m.skySampler = d.createSampler({
      addressModeU: "repeat", addressModeV: "clamp-to-edge",
      magFilter: "linear", minFilter: "linear" });
    m.airSampler = d.createSampler({
      addressModeU: "clamp-to-edge", addressModeV: "clamp-to-edge",
      addressModeW: "clamp-to-edge", magFilter: "linear", minFilter: "linear" });
    m.gridSampler = d.createSampler({
      addressModeU: wrap, addressModeV: wrap, addressModeW: "clamp-to-edge",
      magFilter: "linear", minFilter: "linear" });
    // The march's tables: the functions averaged over the sun's disc, then
    // their rests without the peak.
    const tables = phaseBufferOf(phase, [
      "liquid_disc", m.hasIce ? "ice_disc" : null, "liquid_rest",
      m.hasIce ? "ice_rest" : null]);
    openAllocations(d);
    m.phaseBuf = d.createBuffer({ label: "witness-march-phase", size: tables.byteLength,
                                  usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    d.queue.writeBuffer(m.phaseBuf, 0, tables);
    await closeAllocations(d, "witness's phase functions", tables.byteLength, m.phaseBuf);
    m._screen = new Map();
    m._screenLayoutHeld = m._screenLayout();
    await m._begin(light, tauDivisor, { onProgress });
    if (lit) await m.take(light);
    return m;
  }

  /** The start of a marcher for `light`: held to the field, its own
   *  parameters and counts, and the grid of the optical depth toward its sun
   *  at `tauDivisor` voxels a texel (_sunTau's pace). */
  async _begin(light, tauDivisor, pace) {
    const m = this;
    const f = m.field;
    const d = m.device;
    m.light = light;
    requireField(light, f);
    m.floorWind = floorWind(light.floor);
    if (!m.geom.cellDims.every((n, k) => n === light.cellDims[k])) {
      throw new Error("the lighting's cells are not the field's");
    }
    if (m.meta.sun_half_angle_deg !== light.sunHalfAngleDeg) {
      throw new Error(`the phase package's disc averages are for a sun of ` +
                      `${m.meta.sun_half_angle_deg} deg, and this light's sun ` +
                      `is ${light.sunHalfAngleDeg} deg`);
    }
    if (!(Number.isInteger(tauDivisor) && tauDivisor >= 1) ||
        m.geom.cellVoxels % tauDivisor) {
      throw new Error(`the optical depth grid's texels (${tauDivisor} voxels) ` +
                      `must tile the cells (${m.geom.cellVoxels})`);
    }
    m.tauDivisor = tauDivisor;
    // The top of the air's grid above the floor, where the table of the air
    // above it begins (lm_up_fill).
    m.gridTop = light.air ? light.levelDz * light.airGridDims[2] : 0.0;
    if (light.air && m.gridTop >= light.levelDz * light.levels) {
      throw new Error("the air's grid reaches the profile's top");
    }
    m.fluxScale = dot3(light.sunIrradiance, LUM);
    openAllocations(d);
    m.paramsBuf = d.createBuffer({
      label: "lightmarch-params", size: m.paramsLayout.nbytes,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    m.cappedBuf = d.createBuffer({
      label: "lightmarch-capped", size: CAPPED_NBYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    // The making's own uniform block: another marcher of this field may be
    // at work under another sun.
    m.uniformBuf = d.createBuffer({
      label: "lightmarch-uniforms", size: UNIFORM_NBYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    d.queue.writeBuffer(m.uniformBuf, 0, f.uniforms(light.sunAzimuth, light.sunElevation));
    await closeAllocations(d, "witness's parameters", null,
                           [m.paramsBuf, m.cappedBuf, m.uniformBuf]);
    m.tauTex = await m._sunTau(tauDivisor, pace);
  }

  /** Take `light` in, the whole of the one this marcher was begun for: its
   *  flux and air on the card, and what the march reads made from them. */
  async take(light) {
    const m = this;
    const d = m.device;
    if (m.evenTex) throw new Error("this marcher has its light already");
    if (light.air && !(light.seaDown?.length === 3)) {
      throw new Error("this light has no light into the water (seaDown)");
    }
    m.light = light;
    const [cx, cy, cz] = light.cellDims;
    const levels = light.levels;
    // The light on the graphics card: what fails to fit ends the march's
    // making (closeAllocations) before anything reads it.
    openAllocations(d);
    m.fluxTex = light.fluxTex ?? halfTexture(d, "witness-flux", light.flux, [cz, cy, cx]);
    const profile = new Float32Array(levels * 4);
    for (let l = 0; l < levels; l++) {
      for (let c = 0; c < 3; c++) profile[4 * l + c] = light.profile[3 * l + c];
    }
    m.profileBuf = d.createBuffer({ label: "witness-profile",
                                    size: profile.byteLength,
                                    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    d.queue.writeBuffer(m.profileBuf, 0, profile);
    // J's texels: the molecules' levels, then the haze's; (z, mu, phi).
    m.airTex = halfTexture(d, "the air's light", light.j,
                           [J_PHI_NODES, J_MU_NODES, 2 * levels]);
    const [gx, gy, gz] = light.airGridDims;
    m.gridTex = light.gridTex ?? halfTexture(d, "the air's grid", light.grid, [gx, gy, gz]);
    await closeAllocations(d, "witness's lighting", cx * cy * cz * 8, [
      m.fluxTex, m.profileBuf, m.airTex, m.gridTex]);
    m.evenTex = await m._evenLight(m.tauTex);
    m.upTex = light.air ? await m._upTable() : null;
    // The table of what the sea reflects (seasky.js): none until it is
    // filled (fillSeaSky), and none without air or the sea.
    m.seaSky = null;
  }

  /** The table of the air above the air's grid by direction (lm_up_fill),
   *  which the march reads at lm_sky: (3 + J_PHI_NODES) x UP_ROWS, filled
   *  once, as lightmarch.py's _up_table. */
  async _upTable() {
    const f = this.field;
    const d = this.device;
    const light = this.light;
    openAllocations(d);
    const tex = d.createTexture({
      label: "witness-up", size: [3 + J_PHI_NODES, UP_ROWS], dimension: "2d",
      format: "rgba16float",
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING });
    d.queue.writeBuffer(this.paramsBuf, 0, this.params([1, 1], { sub: 1 }));
    d.queue.writeBuffer(this.cappedBuf, 0, new Uint32Array(4));
    const enc = d.createCommandEncoder({ label: "lm_up_fill" });
    const cp = enc.beginComputePass();
    cp.setPipeline(this.upPipeline);
    cp.setBindGroup(0, f.sceneGroup(null, this.uniformBuf));
    cp.setBindGroup(1, f.layouts.emptyGroup);
    cp.setBindGroup(2, d.createBindGroup({ layout: this.upLayout, entries: [
      { binding: 0, resource: { buffer: this.paramsBuf } },
      { binding: 11, resource: this.airTex.createView() },
      { binding: 12, resource: this.airSampler },
      { binding: 15, resource: { buffer: this.cappedBuf } },
      { binding: 16, resource: tex.createView() }] }));
    cp.dispatchWorkgroups(Math.ceil(UP_ROWS * J_PHI_NODES / 64));
    cp.end();
    // The pass is submitted below; what it is made of is checked first.
    await closeAllocations(d, "the table of the air above the grid", null, tex);
    d.queue.submit([enc.finish()]);
    await this.checkCapped("the table of the air above the grid");
    return tex;
  }

  /** What lm_sky holds: the table of the air above the grid with air, else
   *  nothing (the browser has no other sky). */
  _skyView() {
    return (this.upTex ?? this.field.dummy2d).createView();
  }

  /**
   * LmParams for an image of `size`, the twin of LightMarcher._params: the
   * render options as render() takes them. Raises where directTau, or
   * nearVoxels, would march past SUN_MARCH_MAX_VOXELS (lightmarch.py's
   * render does the same).
   */
  params(size, { sub = SUB, stepVoxels = STEP_VOXELS, seed = 0,
                 through = "thinned", sunDisc = true, directTau = false,
                 evenGain = 1.0, firstGain = 1.0, beamThinned = true,
                 nearVoxels = NEAR_VOXELS, airDtau = AIR_DTAU, airDz = AIR_DZ,
                 grid = true, up = true, windSpeed = null, fov = null,
                 onStepVoxels = null, lodDegrees = 0, closeAt = CLOSE_AT,
                 tauDivisor = this.tauDivisor, seaSky = null, sea: mode = "guided" } = {}) {
    const f = this.field;
    const light = this.light;
    if (!THROUGH.includes(through)) {
      throw new Error(`through is one of ${THROUGH.join(", ")}; got ${through}`);
    }
    requireSunMarchBound(this.sunPathVoxels(), { directTau, nearVoxels });
    // The floor is black unless windSpeed (m/s, at 12.5 m) is given: then it
    // is the sea, the path tracer's, seen by the march but not by the light.
    let sea = null;
    if (windSpeed !== null) {
      const [lo, hi] = WIND_RANGE_M_S;
      if (!(windSpeed >= lo && windSpeed <= hi)) {
        throw new Error(`the sea needs a wind speed from ${lo.toFixed(2)} to ` +
                        `${hi} m/s (WIND_RANGE_M_S); got ${windSpeed}`);
      }
      if (!(fov > 0)) {
        throw new Error(`the sea needs the view's field of view; got ${fov}`);
      }
      sea = { windSpeed, fov, down: light.air ? light.seaDown : null };
      const table = this.seaSky;
      seaSky ??= seaSkyParams(mode, table?.settings ?? null, table?.height);
    }
    const b = this.geom;
    let air = null;
    if (light.air) {
      air = { desc: light.air, levelDz: light.levelDz, levels: light.levels,
              airDtau, airDz, gridTop: this.gridTop, grid: null };
      if (grid) {
        air.grid = { lo: light.airGridLo, cell: light.airGridCell,
                     dims: light.airGridDims };
      }
    }
    return marchParams(this.paramsLayout, {
      size, sub, seed, cellDims: b.cellDims, cellSize: b.cellSize,
      cellVoxels: b.cellVoxels, tauDivisor,
      stepVoxel: f.stepVoxel, stepVoxels, nearVoxels,
      tauSteps: tauSteps({ bmin: f.bmin, bmax: f.bmax, periodic: f.periodic,
                           sunElevation: light.sunElevation,
                           stepVoxel: f.stepVoxel, stepVoxels,
                           cellSize: b.cellSize, cellVoxels: b.cellVoxels,
                           zLevels: f.zLevels }),
      sunIrradiance: light.sunIrradiance,
      // With air the air above the grid's top is read from its table
      // (lm_up_fill) unless `up` is false, when it is marched.
      sunHalfAngleDeg: light.sunHalfAngleDeg, skyOn: Boolean(light.air) && up,
      liquidCoalbedo: this.meta.liquid_coalbedo,
      liquidAsymmetry: this.meta.liquid_asymmetry,
      iceCoalbedo: this.hasIce ? this.meta.ice_coalbedo : null,
      iceAsymmetry: this.hasIce ? this.meta.ice_asymmetry : null,
      hasIce: this.hasIce, through: THROUGH.indexOf(through), sunDisc,
      directTau, beamThinned, evenGain, firstGain,
      peakShare: this.meta.peak_share, sea, air, onStepVoxels, lodDegrees,
      closeAt, seaSky, tauLines: this._lines(tauDivisor),
    });
  }

  /** How the grid of the optical depth toward the sun lies (sunLines). */
  get tauLines() { return this._lines(this.tauDivisor); }

  _lines(tauDivisor) {
    const { shape, bmin, bmax, periodic, zLevels } = this.field;
    const { sunAzimuth, sunElevation } = this.light;
    return sunLines({ shape, bmin, bmax, periodic, zLevels, tauDivisor, sunAzimuth,
                      sunElevation });
  }

  /**
   * Fill the table of what the sea reflects by `settings` (seasky.js), in
   * slabs of `slabS`, and draw with it from then on; until then with the one
   * there was, if any. For a light in air over the sea alone: another has
   * nothing to file. `planS` and onSlab() as _sunTau's onProgress.
   */
  async fillSeaSky(settings = SEA_SKY, { slabS = BUDGET_S, planS = null,
                                         onSlab = null } = {}) {
    if (!this.light.air || this.floorWind === null) {
      throw new Error("the sea's sky is for a light in air over the sea");
    }
    const table = await fillSeaSky(this, settings, {
      nextPlanes: (slab) => tauSlabPlanes({ ...slab, slabS, planS }), onSlab });
    this.seaSky?.destroy();
    this.seaSky = table;
    return table;
  }

  /** What lm_meet_sea reads the table from: nothing while there is none. */
  _seaSkyView() {
    return (this.seaSky?.tex ?? this.field.dummy3d).createView();
  }

  /** The even term's light by cell (lm_even), from the flux and the grid
   *  of the depth toward the sun `tauTex` at `tauDivisor`. */
  async _evenLight(tauTex, tauDivisor = this.tauDivisor, { onProgress = null } = {}) {
    const f = this.field;
    const d = this.device;
    const [cx, cy, cz] = this.geom.cellDims;
    openAllocations(d);
    const tex = d.createTexture({
      label: "witness-even", size: [cz, cy, cx], dimension: "3d",
      format: "rgba16float",
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING });
    const p = this.params([1, 1], { sub: 1, tauDivisor });
    d.queue.writeBuffer(this.cappedBuf, 4 * EVEN_WRITTEN_WORD, new Uint32Array(1));
    const scene = f.sceneGroup(tauTex.createView(), this.uniformBuf);
    const group = d.createBindGroup({ layout: this.evenLayout, entries: [
      { binding: 0, resource: { buffer: this.paramsBuf } },
      { binding: 1, resource: this.fluxTex.createView() },
      { binding: 8, resource: tex.createView() },
      { binding: 15, resource: { buffer: this.cappedBuf } }] });
    await closeAllocations(d, "witness's even light", cx * cy * cz * 8, tex);
    // A slab of the cells along x a job, each sized to BUDGET_S of its own
    // time on the card from the last one's, as the grid's fill is: on a
    // weak card the whole pass is most of a second, and a driver ends a
    // job at 2 s.
    const t0 = performance.now();
    let planes = 1;
    let x0 = 0;
    let roundStart = t0;
    while (x0 < cx) {
      const n = Math.min(planes, cx - x0);
      this.paramsLayout.write(p, { row_base: x0 });
      d.queue.writeBuffer(this.paramsBuf, 0, p);
      const enc = d.createCommandEncoder({ label: "lm_even" });
      const cp = enc.beginComputePass();
      cp.setPipeline(this.evenPipeline);
      cp.setBindGroup(0, scene);
      cp.setBindGroup(1, f.layouts.emptyGroup);
      cp.setBindGroup(2, group);
      cp.dispatchWorkgroups(Math.ceil(cz / 8), Math.ceil(cy / 8), n);
      cp.end();
      const ahead = d.queue.onSubmittedWorkDone().then(() => performance.now());
      d.queue.submit([enc.finish()]);
      const done = d.queue.onSubmittedWorkDone().then(() => performance.now());
      const [tAhead, tDone] = await Promise.all([ahead, done]);
      x0 += n;
      planes = tauSlabPlanes({ n, ownS: (tDone - tAhead) / 1000,
                               waitS: (tAhead - roundStart) / 1000, rest: cx - x0,
                               elapsedS: (tDone - t0) / 1000, slabS: BUDGET_S,
                               planS: null });
      roundStart = tDone;
      try {
        onProgress?.(1);
      } catch (err) {
        retireAfterSubmittedWork(d, tex);
        throw err;
      }
    }
    try {
      await this.checkCapped("the even term's light",
                              { written: cx * cy * cz, word: EVEN_WRITTEN_WORD });
    } catch (err) {
      retireAfterSubmittedWork(d, tex);
      throw err;
    }
    return tex;
  }

  /**
   * Fill the grid of the optical depth toward the sun again at `tauDivisor`
   * voxels a texel, and the even term from it, beside the ones in use; then
   * put both in their place at once, and let the old go. Until then the
   * marcher is as it was, so a frame drawn meanwhile reads one grid with
   * its own divisor. Resolves whether anything changed. A failure (out of
   * memory, say) leaves the marcher as it was, and throws. onProgress(share)
   * after every slab of the depth; what it throws ends the fill, as a
   * failure does.
   */
  async setTauDivisor(tauDivisor, { onProgress = null } = {}) {
    if (!(Number.isInteger(tauDivisor) && tauDivisor >= 1) ||
        this.geom.cellVoxels % tauDivisor) {
      throw new Error(`the optical depth grid's texels (${tauDivisor} voxels) ` +
                      `must tile the cells (${this.geom.cellVoxels})`);
    }
    if (tauDivisor === this.tauDivisor) return false;
    const t0 = performance.now();
    const tau = await this._sunTau(tauDivisor, { slabS: GRID_FILL_SLAB_S,
                                                 planS: GRID_FILL_PLAN_S, onProgress });
    let even;
    try {
      const t1 = performance.now();
      even = await this._evenLight(tau, tauDivisor, { onProgress });
      this.evenSeconds = (performance.now() - t1) / 1000;
    } catch (err) {
      retireAfterSubmittedWork(this.device, tau);
      throw err;
    }
    this.fillSeconds = (performance.now() - t0) / 1000;
    retireAfterSubmittedWork(this.device, this.tauTex, this.evenTex);
    this.tauTex = tau;
    this.evenTex = even;
    this.tauDivisor = tauDivisor;
    return true;
  }

  /** The grid of the optical depth toward the sun's centre, a texel every
   *  tauDivisor voxels, as the r16float texture the march binds as light_tau:
   *  by lines to the sun (lm_tau_lines) where sunLines has them, else by
   *  places (lm_tau). A slab of field-x planes at a time is written into a
   *  buffer in half precision, each copied on into the texture (core WebGPU
   *  cannot store r16float from a compute shader); the slabs are sized to
   *  `slabS` of their own time on the card, and to `planS` for the whole
   *  where it is given (tauSlabPlanes). onProgress(share) after each; what
   *  it throws ends the fill, and its memory is given back. */
  async _sunTau(tauDivisor = this.tauDivisor,
                { slabS = BUDGET_S, planS = null, onProgress = null } = {}) {
    const f = this.field;
    const d = this.device;
    let [cx, cy, cz] = f.shape.map((n) => Math.ceil(n / tauDivisor));
    const lines = this._lines(tauDivisor);
    if (lines !== null) {
      [cx, cy] = lines.ring;
      cz = lines.levels;
    }
    openAllocations(d);
    const tex = d.createTexture({
      label: "witness-tau", size: [cz, cy, cx], dimension: "3d", format: TAU_FORMAT,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST |
             GPUTextureUsage.COPY_SRC });
    const pitch = Math.ceil(cz * TAU_TEXEL_BYTES / 256) * 256;   // as lm_tau
    // lm_tau_lines takes 8 planes a workgroup.
    const across = lines === null ? 1 : 8;
    const slab = across * Math.max(1, Math.min(
      Math.ceil(cx / across), Math.floor(TAU_SLAB_BYTES / (pitch * cy * across))));
    const stage = d.createBuffer({
      label: "witness-tau-slab", size: slab * pitch * cy,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const scene = f.sceneGroup(null, this.uniformBuf);
    const group = d.createBindGroup({ layout: this.tauLayout, entries: [
      { binding: 0, resource: { buffer: this.paramsBuf } },
      { binding: 4, resource: this.hopsTex.createView() },
      { binding: 9, resource: { buffer: stage } },
      { binding: 15, resource: { buffer: this.cappedBuf } }] });
    await closeAllocations(d, "the grid of the optical depth toward the sun",
                           cx * cy * cz * TAU_TEXEL_BYTES, [tex, stage]);
    const p = this.params([1, 1], { sub: 1, tauDivisor });
    d.queue.writeBuffer(this.cappedBuf, 0, new Uint32Array(WRITTEN_WORD + 1));
    let planes = across;
    let x0 = 0;
    let slabs = 0;
    const t0 = performance.now();
    let roundStart = t0;
    while (x0 < cx) {
      const n = Math.min(Math.max(Math.floor(planes / across), 1) * across, slab, cx - x0);
      this.paramsLayout.write(p, { row_base: x0 });
      d.queue.writeBuffer(this.paramsBuf, 0, p);
      const enc = d.createCommandEncoder({ label: "lm_tau" });
      const cp = enc.beginComputePass();
      cp.setPipeline(lines === null ? this.tauPipeline : this.linesPipeline);
      cp.setBindGroup(0, scene);
      cp.setBindGroup(1, f.layouts.emptyGroup);
      cp.setBindGroup(2, group);
      if (lines === null) cp.dispatchWorkgroups(Math.ceil(cz / 16), Math.ceil(cy / 8), n);
      else cp.dispatchWorkgroups(Math.ceil(cy / 8), Math.ceil(n / 8), 1);
      cp.end();
      enc.copyBufferToTexture({ buffer: stage, bytesPerRow: pitch, rowsPerImage: cy },
                              { texture: tex, origin: [0, 0, x0] }, [cz, cy, n]);
      // What is queued ahead of the slab (the viewer's frames) and the slab
      // itself, timed apart: the slab is sized to its own time on the card,
      // the frames' to the floor that keeps the whole fill to planS.
      const ahead = d.queue.onSubmittedWorkDone().then(() => performance.now());
      d.queue.submit([enc.finish()]);
      const done = d.queue.onSubmittedWorkDone().then(() => performance.now());
      const [tAhead, tDone] = await Promise.all([ahead, done]);
      x0 += n;
      slabs += 1;
      planes = tauSlabPlanes({ n, ownS: (tDone - tAhead) / 1000,
                               waitS: (tAhead - roundStart) / 1000, rest: cx - x0,
                               elapsedS: (tDone - t0) / 1000, slabS, planS });
      roundStart = tDone;
      try {
        onProgress?.(x0 / cx);
      } catch (err) {
        retireAfterSubmittedWork(d, stage, tex);
        throw err;
      }
    }
    this.tauSeconds = (performance.now() - t0) / 1000;
    this.tauSlabs = slabs;
    retireAfterSubmittedWork(d, stage);
    try {
      await this.checkCapped("the grid of the optical depth toward the sun",
                              { written: Math.ceil(cz / 2) * cy * cx });
    } catch (err) {
      retireAfterSubmittedWork(d, tex);
      throw err;
    }
    return tex;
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

  /** Throw where a capped loop reached its cap since the counts were last
   *  cleared, or, with `written`, where the threads counted in `word`
   *  (lm_tau's, a pair of texels each; lm_even's, a cell each) did not
   *  write that many: a job the driver ended part-way comes back as
   *  done (onSubmittedWorkDone resolves), and a grid with a part missing
   *  must not be drawn from. */
  async checkCapped(what, { written = null, word = WRITTEN_WORD,
                            buffer = this.cappedBuf } = {}) {
    const counts = new Uint32Array(await this._read(buffer));
    if (written !== null && counts[word] !== written) {
      const unit = word === WRITTEN_WORD ? "pairs of texels" : "cells";
      throw new Error(`${what}: ${counts[word]} of its ${written} ${unit} were ` +
                      "written; a job on the card did not run to its end, and " +
                      "the result is void");
    }
    const hit = CAPPED.map((name, k) => (counts[k] ? `${counts[k]} x ${name}` : null))
      .filter(Boolean);
    if (hit.length) {
      throw new Error(`${what}: loops reached their caps (${hit.join("; ")}); ` +
                      "the result is void");
    }
  }

  /** The grid of the optical depth toward the sun as it is stored, (cx, cy, cz)
   *  in order, float32: its columns places, or lines (LightMarcher.read_tau). */
  async readTau() {
    return this._readTexture(this.tauTex, TAU_TEXEL_BYTES, Float32Array,
                             (raw) => (at) => fromHalf(raw[at]), Uint16Array);
  }

  /** How far a ray may hop from each cell, (cx, cy, cz) in order: the codes
   *  of bricks.wgsl's head. */
  async readHops() {
    return this._readTexture(this.hopsTex, 4, Uint32Array,
                             (raw) => (at) => raw[at], Uint32Array);
  }

  /** A 3D texture (z, y, x) of `bytes` a texel, one channel, as an `Out` in
   *  field order: `read` gives the value of the texel at an index of the
   *  copy, seen as a `Raw`. */
  async _readTexture(tex, bytes, Out, read, Raw) {
    const d = this.device;
    const [cz, cy, cx] = [tex.width, tex.height, tex.depthOrArrayLayers];
    const row = Math.ceil(cz * bytes / 256) * 256;
    const buf = d.createBuffer({ size: row * cy * cx,
                                 usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    const enc = d.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: tex },
                            { buffer: buf, bytesPerRow: row, rowsPerImage: cy },
                            [cz, cy, cx]);
    d.queue.submit([enc.finish()]);
    const value = read(new Raw(await this._read(buf)));
    buf.destroy();
    const out = new Out(cx * cy * cz);
    for (let x = 0; x < cx; x++) {
      for (let y = 0; y < cy; y++) {
        for (let z = 0; z < cz; z++) {
          out[(x * cy + y) * cz + z] = value((x * cy + y) * row / bytes + z);
        }
      }
    }
    return out;
  }

  /** What lm_ray reads of group 2, over the parameters in `paramsBuf`. */
  marchEntries(paramsBuf, { beamThinned = true, cappedBuf = this.cappedBuf } = {}) {
    return [
      { binding: 0, resource: { buffer: paramsBuf } },
      { binding: 1, resource: (beamThinned ? this.evenTex : this.fluxTex).createView() },
      { binding: 2, resource: this.fluxSampler },
      { binding: 3, resource: { buffer: this.phaseBuf } },
      { binding: 4, resource: this.hopsTex.createView() },
      { binding: 5, resource: this._skyView() },
      { binding: 6, resource: this.skySampler },
      { binding: 10, resource: { buffer: this.profileBuf } },
      { binding: 11, resource: this.airTex.createView() },
      { binding: 12, resource: this.airSampler },
      { binding: 13, resource: this.gridTex.createView() },
      { binding: 14, resource: this.gridSampler },
      { binding: 15, resource: { buffer: cappedBuf } }];
  }

  /** Group 2 of lm_pixel, writing into `out` (a storage buffer of a vec4 a
   *  pixel). */
  pixelGroup(out, { beamThinned = true } = {}) {
    return this.device.createBindGroup({ label: "lm_pixel", layout: this.layout, entries: [
      ...this.marchEntries(this.paramsBuf, { beamThinned }),
      { binding: 7, resource: { buffer: out } },
      { binding: 17, resource: this._seaSkyView() }] });
  }

  /** The scene group for `view` (packUniforms' view, whose sun must be the
   *  light's): writes the uniform block and returns [group, words]. */
  sceneFor(view, { sea = false } = {}) {
    const light = this.light;
    if (Math.abs(view.sunAzimuth - light.sunAzimuth) > 1e-6 ||
        Math.abs(view.sunElevation - light.sunElevation) > 1e-6) {
      throw new Error("the view's sun is not the lighting's");
    }
    const words = this.field.writeUniforms(light.sunAzimuth, light.sunElevation, view);
    return [this.field.sceneGroup(this.tauTex.createView(), undefined, { sea }), words];
  }

  /**
   * The image `view` sees (packUniforms' view: its outputSize), in linear
   * radiance: { radiance (h w 3, pixel order), depth (h w), seconds,
   * params, uniforms }. `opts` are LightMarcher.render's (camelCase), and
   * budgetS, a submission's time on the GPU.
   */
  async render(view, opts = {}) {
    const { budgetS = BUDGET_S, ...marchOpts } = opts;
    const d = this.device;
    const [w, h] = view.outputSize;
    const sea = (marchOpts.windSpeed ?? null) !== null;
    requireFloor(this.floorWind, marchOpts.windSpeed ?? null);
    if (sea && this.light.air && (marchOpts.sea ?? "guided") !== "traced") {
      if (this.seaSky === null) await this.fillSeaSky();
    }
    const [scene, uniforms] = this.sceneFor(view, { sea });
    const out = d.createBuffer({ label: "witness-out", size: w * h * 16,
                                 usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const group = this.pixelGroup(out, marchOpts);
    const params = this.params([w, h], { ...marchOpts,
                                         fov: sea ? view.camera.fov : null });
    d.queue.writeBuffer(this.cappedBuf, 0, new Uint32Array(4));
    const t0 = performance.now();
    // Tiles of rows x cols, multiples of 8 (the workgroup) sized to the
    // budget: whole rows while 8 of them fit it, else columns of 8 rows (a
    // dispatch too long to yield loses the device), as LightMarcher.render.
    let rows = 8;
    let cols = w;
    let y0 = 0;
    while (y0 < h) {
      const n = Math.min(rows, h - y0);
      let x0 = 0;
      while (x0 < w) {
        const c = Math.min(cols, w - x0);
        this.paramsLayout.write(params, { row_base: y0, col_base: x0 });
        d.queue.writeBuffer(this.paramsBuf, 0, params);
        const t1 = performance.now();
        const enc = d.createCommandEncoder({ label: "lm_pixel" });
        const cp = enc.beginComputePass();
        cp.setPipeline(this.pipeline);
        cp.setBindGroup(0, scene);
        cp.setBindGroup(1, this.field.layouts.emptyGroup);
        cp.setBindGroup(2, group);
        cp.dispatchWorkgroups(Math.ceil(c / 8), Math.ceil(n / 8), 1);
        cp.end();
        d.queue.submit([enc.finish()]);
        await d.queue.onSubmittedWorkDone();
        const took = (performance.now() - t1) / 1000;
        x0 += c;
        const fit = n * c * budgetS / Math.max(took, 1e-4);   // pixels
        if (fit >= 8 * w) {
          rows = Math.ceil(Math.floor(Math.min(fit / w, h)) / 8) * 8;
          cols = w;
        } else {
          rows = 8;
          cols = Math.max(8, Math.floor(Math.floor(fit) / 64) * 8);
        }
      }
      y0 += n;
    }
    const seconds = (performance.now() - t0) / 1000;
    const pix = new Float32Array(await this._read(out));
    retireAfterSubmittedWork(d, out);
    await this.checkCapped("the march");
    const radiance = new Float32Array(w * h * 3);
    const depth = new Float32Array(w * h);
    for (let i = 0; i < w * h; i++) {
      radiance[3 * i] = pix[4 * i];
      radiance[3 * i + 1] = pix[4 * i + 1];
      radiance[3 * i + 2] = pix[4 * i + 2];
      depth[i] = pix[4 * i + 3];
    }
    this.paramsLayout.write(params, { row_base: 0, col_base: 0 });
    return { radiance, depth, seconds, params, uniforms, width: w, height: h };
  }

  // -- the march on screen ---------------------------------------------------

  /**
   * The march on screen (lightmarch/screen.wgsl lm_screen): one ray a pixel, where
   * glimpse's camera_ray puts it, drawn by a render pipeline into `formats`
   * (the sample's, then with `guide` the motion guide's), tone mapped as
   * glimpse's sample is unless `toneMap` is false (the exposure meter's
   * linear radiance). The pipeline, or a promise of it while it compiles; a
   * build that failed is thrown again by every later request.
   */
  screenPipeline({ toneMap, guide, formats }) {
    const key = `${toneMap}|${guide}|${formats.join("+")}`;
    const held = this._screen.get(key);
    if (held) {
      if (held.error) throw held.error;
      return held.pipeline ?? held.promise;
    }
    const d = this.device;
    const f = this.field;
    const module = d.createShaderModule({
      label: `lm_screen(${key})`,
      code: specializeShader(this.sources.march, {
        periodic: f.periodic, nested: false, lightCache: false,
        unevenLevels: f.uneven, fieldBricks: f.store.bricks,
        toneMap, motionGuide: guide }),
    });
    const entry = { pipeline: null, promise: null, error: null };
    entry.promise = d.createRenderPipelineAsync({
      label: `lm_screen(${key})`,
      layout: d.createPipelineLayout({
        bindGroupLayouts: [f.layouts.scene, f.layouts.empty, this._screenLayoutHeld] }),
      vertex: { module, entryPoint: "vs_main" },
      fragment: { module, entryPoint: "lm_screen",
                  targets: formats.map((format) => ({ format })) },
      primitive: { topology: "triangle-list" },
    }).then((pipeline) => {
      entry.pipeline = pipeline;
      return pipeline;
    }, (err) => {
      entry.error = new Error(`witness's march on screen (${key}) failed to ` +
                              `build: ${err?.message || err}`);
      console.error(`soar: ${entry.error.message}`);
      throw entry.error;
    });
    this._screen.set(key, entry);
    return entry.promise;
  }

  /** lm_screen's group 2: lm_pixel's, seen from the fragment stage,
   *  without its output (binding 7). */
  _screenLayout() {
    const vis = GPUShaderStage.FRAGMENT;
    const entry = (binding, kind) => ({ binding, visibility: vis, ...kind });
    const tex3d = { texture: { sampleType: "float", viewDimension: "3d" } };
    const hops = { texture: { sampleType: "uint", viewDimension: "3d" } };
    const samp = { sampler: { type: "filtering" } };
    const ro = { buffer: { type: "read-only-storage" } };
    return this.device.createBindGroupLayout({
      label: "lm_screen", entries: [
        entry(0, { buffer: { type: "uniform" } }), entry(1, tex3d), entry(2, samp),
        entry(3, ro), entry(4, hops),
        entry(5, { texture: { sampleType: "float", viewDimension: "2d" } }),
        entry(6, samp), entry(10, ro), entry(11, tex3d), entry(12, samp),
        entry(13, tex3d), entry(14, samp),
        entry(15, { buffer: { type: "storage" } }), entry(17, tex3d)] });
  }

  /** lm_screen's group 2 over `paramsBuf` (screenParams' words). */
  screenGroup(paramsBuf, { beamThinned = true } = {}) {
    return this.device.createBindGroup({ label: "lm_screen", layout: this._screenLayoutHeld,
      entries: [...this.marchEntries(paramsBuf, { beamThinned }),
                { binding: 17, resource: this._seaSkyView() }] });
  }

  /** The longest path toward the sun through the field, in voxels
   *  (sunPathVoxels): what a march all the way would take from a point. */
  sunPathVoxels() {
    const f = this.field;
    return sunPathVoxels({ bmin: f.bmin, bmax: f.bmax, periodic: f.periodic,
                           sunAzimuth: this.light.sunAzimuth,
                           sunElevation: this.light.sunElevation,
                           stepVoxel: f.stepVoxel, zLevels: f.zLevels });
  }

  /** LmParams for lm_screen: params' (render's options), one ray a pixel,
   *  for a picture `width` pixels wide (the sea's pixel angle reads it; the
   *  image's size is otherwise the uniform block's there, camera_ray). */
  screenParams(width, opts = {}) {
    requireFloor(this.floorWind, opts.windSpeed ?? null);
    return this.params([width, 1], { ...opts, sub: 1 });
  }

  /** How many times each loop has reached its cap (CAPPED's order) since
   *  the counts were last cleared. */
  async cappedCounts() {
    return new Uint32Array(await this._read(this.cappedBuf)).slice(0, CAPPED.length);
  }

  /** Let go of the light; and, unless `field` is false, of what the marchers
   *  of this field share (beside). */
  destroy({ field = true } = {}) {
    retireAfterSubmittedWork(this.device, this.paramsBuf, this.cappedBuf, this.uniformBuf,
                             this.fluxTex, this.profileBuf, this.airTex, this.gridTex,
                             this.tauTex, this.evenTex, this.upTex, this.seaSky?.tex,
                             ...(field ? [this.phaseBuf, this.hopsTex] : []));
  }
}
