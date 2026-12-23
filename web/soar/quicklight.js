// The quick light: the light witness's march reads, made without photons, in
// a tenth of a second on a fast card and a second or two on a slow one, for
// glimpse. What is solved, and how, is told at the head of
// shader/quicklight/params.wgsl. The twin of cloudyview/soar/quicklight.py:
// the same grids, the same passes in the same order, in jobs short enough for
// any card and for the frames drawn between them.
//
//   const quick = await QuickLight.create(field, sources);
//   const ask = await quick.outline({ sunAzimuth, phase, ... });  // the light, empty
//   const march = await LightMarcher.create(field, ask, sources, phase,
//     { majorantBuf: quick.majorantBuf, lit: false });
//   await march.take(await quick.fill(ask, march));
//
// A light is the march's (lightmarch.js's head), but that its flux and the
// air's grid are textures on the card (fluxTex, gridTex) and never leave it.
//
// With `night` it is the light of the night city instead (nightOutline), of the
// moon, the sky and the city below, which the city's own picture is made with
// (shader/city/nightsky.wgsl).

"use strict";

import { brickBuilder } from "./bricks.js";
import { UNIFORM_NBYTES } from "./constants.js";
import { closeAllocations, openAllocations, retireAfterSubmittedWork } from "./gpu.js";
import { toHalves } from "./half.js";
import { GRID_HEADROOM_M, GRID_M, LEVELS, LEVEL_DZ, MU_BINS, PHI_BINS, cellGeometry,
         describePhase, dot3, fieldForm, roundHalfEven, witnessAir,
         witnessLayouts } from "./lightbake.js";
import { airScattered, floorOf, floorWind, seaDown, sharedJobS,
         sunLinesParams } from "./lightmarch.js";
import { COX_MUNK, LUM, SUN_IRRADIANCE } from "./pathtracer.js";
import { formKey, once } from "./programcache.js";
import { formSwitches, specializeShader } from "./shader.js";
import { structLayout } from "./structs.js";

// quicklight.py's settings, where each is explained.
export const SIDES = [1, 3].flatMap((m) => [3, 4, 5, 6, 7, 8].map((k) => m * 2 ** k))
  .sort((a, b) => a - b);
export const Z_MOST = 128;
export const VOLUME_CELLS = 2 ** 20;
export const TAPS = 3;
export const CLEAR_SIGMA = [8.0, 8.0, 0.15];
export const ROUNDS = 2;
export const ORDERS = 6;
export const CYCLES = 2;
export const COARSEST_RELAXATIONS = 8;
export const DIRECTIONS = [6, 8];
export const REACH = 0.4;
export const PROFILE_POINTS = 128;
export const COPIES = 4;
export const BLOCK = 2;
export const COLUMNS_MOST = 128;

export const NIGHT_IRRADIANCE = Object.freeze([Math.PI, 0.0, 0.0]);
export const NIGHT_AIR = Object.freeze({
  ...witnessAir({ hazeDry: 0.0, relativeHumidity: 0.0 }), rayleigh: [1e-9, 1e-9, 1e-9] });

// The time a job may take on the card (s).
export const BUDGET_S = 0.1;
// A parameter block's stride (bytes).
export const SLOT = 256;

const VOLUME_FORMAT = "rgba16float";
// The bindings of group 2 each entry point uses.
export const USES = {
  ql_kernel_fill: [0, 3], ql_first_fill: [0, 17], ql_clear: [0, 18],
  ql_sea_fill: [0, 21],
  ql_scatter: [0, 1, 2, 3, 17, 18], ql_transport: [0, 1, 2, 16, 17, 18, 21],
  ql_views_fill: [0, 1, 2, 8, 16, 17, 18], ql_sea_views: [0, 1, 7, 8, 18, 21],
  ql_fill: [0, 4], ql_depth: [0, 4], ql_setup: [0, 4, 5, 6, 7, 8],
  ql_coarsen: [0, 5], ql_relax: [0, 5, 6, 7],
  ql_restrict: [0, 5, 6, 7], ql_prolong: [0, 7],
  ql_emit: [0, 4, 7, 11], ql_shrink: [9, 11],
  ql_profile: [0, 4, 8, 9, 10, 18],
  ql_gather: [0, 4, 7, 8, 9, 10, 13, 20], ql_flux: [0, 4, 10, 12, 13, 19],
  ql_grid: [0, 4, 7, 8, 9, 10, 14],
};

const product = (a) => a.reduce((n, v) => n * v, 1);

/** The blocks of the march's cells along x, y and z (quicklight.py's
 *  block_dims). */
export const blockDims = ([cx, cy, cz]) =>
  [Math.ceil(cx / BLOCK), Math.ceil(cy / BLOCK), cz];

/** The volume's cells along x, y and z (quicklight.py's volume_dims). */
export function volumeDims(shape, extent) {
  let best = null;
  for (const nx of SIDES) {
    if (nx > Math.max(shape[0], SIDES[0])) continue;
    const far = (n) => Math.abs(Math.log(n / (nx * extent[1] / extent[0])));
    const ny = SIDES.reduce((a, n) => (far(n) < far(a) ? n : a));
    const side = Math.max(extent[0] / nx, extent[1] / ny);
    let nz = Math.min(Math.max(extent[2] / (0.75 * side), 48), Z_MOST,
                      Math.max(shape[2] / 2, 8));
    nz = Math.floor(nz / 8) * 8;
    if (best === null || nx * ny * nz <= VOLUME_CELLS) best = [nx, ny, nz];
  }
  return best;
}

/** The cells of each of multigrid's levels. */
export function multigridLevels(dims) {
  const levels = [[...dims]];
  while (levels.at(-1).slice(0, 2).every((n) => n % 2 === 0 && n > 4)) {
    const [x, y, z] = levels.at(-1);
    levels.push([x / 2, y / 2, z]);
  }
  return levels;
}

/**
 * QlParams for the outline `light`, but for the members each pass sets:
 * quicklight.py's quick_params, word for word. `meta` is the phase package's and
 * `shares` the field's (iceshare.js).
 */
export function quickParams(layout, light, { dims, bmin, bmax, meta, shares, tauLines,
                                            directions: [bands, azimuths] = DIRECTIONS }) {
  if (tauLines === undefined) throw new Error("quickParams: give the marcher's tauLines");
  const extent = bmax.map((v, k) => v - bmin[k]);
  // numpy's mean of three.
  const scaled = (coalbedo, g) =>
    coalbedo.map((c, k) => 1.0 - (1.0 - c) * g[k]).reduce((s, v) => s + v, 0.0) / 3;
  const air = light.air;
  const wind = floorWind(light.floor);
  return layout.pack({
    dims, taps: TAPS, cell: extent.map((v, k) => v / dims[k]),
    clear_sigma: CLEAR_SIGMA.map((v) => v / extent[2]),
    sun_irradiance: light.sunIrradiance, flux_scale: dot3(light.sunIrradiance, LUM),
    rayleigh: air.rayleigh, rayleigh_height: air.rayleigh_height,
    haze_albedo: air.haze_albedo, haze: air.haze, haze_height: air.haze_height,
    haze_g: air.haze_g, level_dz: light.levelDz, levels: light.levels,
    liquid_scaled: scaled(meta.liquid_coalbedo, meta.liquid_asymmetry),
    ice_scaled: shares.ice ? scaled(meta.ice_coalbedo, meta.ice_asymmetry) : 0.0,
    rain_scaled: shares.rain ? scaled(meta.rain_coalbedo, meta.rain_asymmetry) : 0.0,
    cell_dims: light.cellDims, cell_voxels: light.cellVoxels,
    mixed: shares.view === null ? 0 : 1,
    sea_alpha2: wind === null ? 0.0 : COX_MUNK[0] + COX_MUNK[1] * wind,
    grid_lo: light.airGridLo, grid_cell: light.airGridCell,
    grid_dims: light.airGridDims, profile_points: PROFILE_POINTS,
    bands, azimuths, reach: REACH, ...sunLinesParams(tauLines),
  });
}

/** Every pass of a light that looks in `sectors` directions, the day's or the
 *  `night`'s, in order (quicklight.py's _passes): { entry, groups, cost,
 *  params, copies }. */
export function passes(dims, cellDims, gridDims, sectors, night = false) {
  const most = night ? 1 : ORDERS;
  const groups = (cells, size) => cells.map((n, k) => Math.ceil(n / size[k]));
  const pass = (entry, workgroups, cost, params = {}, copies = null) => {
    const [x, y = 1, z = 1] = workgroups;
    return { entry, groups: [x, y, z], cost, params, copies };
  };
  const bins = MU_BINS * PHI_BINS;
  const levels = multigridLevels(dims);
  const cells = levels.map((d) => product(d) / 1e6);         // millions
  const box = groups(dims, [4, 4, 4]);
  const means = gridDims[2] * (sectors + 1);

  const column = (orders) => [
    ...Array.from({ length: orders }, () => [
      pass("ql_scatter", [Math.ceil(bins / 64), LEVELS], 1.7),
      pass("ql_transport", [Math.ceil(bins / 32)], 1.1, { colour: 0 }),
      pass("ql_transport", [Math.ceil(bins / 32)], 1.1, { colour: 1 })]).flat(),
    pass("ql_views_fill", [Math.ceil(LEVELS / 16)], 1.8),
    pass("ql_sea_views", [1], 6.0)];
  const relax = (level, times) => {
    const across = groups(levels[level].slice(0, 2), [16, 8]);
    return Array.from({ length: times }, () => [0, 1].map((colour) =>
      pass("ql_relax", across, 14.0 * cells[level], { level, colour }))).flat();
  };
  const cycle = () => {
    const last = levels.length - 1;
    const out = [];
    for (let l = 0; l < last; l++) {
      out.push(...relax(l, 1), pass("ql_restrict", groups(levels[l + 1], [4, 4, 4]),
                                    18.0 * cells[l], { level: l + 1 }));
    }
    out.push(...relax(last, COARSEST_RELAXATIONS));
    for (let l = last - 1; l >= 0; l--) {
      out.push(pass("ql_prolong", groups(levels[l], [4, 4, 4]), 3.0 * cells[l],
                    { level: l }), ...relax(l, 1));
    }
    return out;
  };
  const emission = () => {
    const out = [pass("ql_emit", box, 4.5 * cells[0], {}, [null, 0])];
    for (let m = 1; m < COPIES; m++) {
      const half = dims.map((n) => Math.max(n >> m, 1));
      out.push(pass("ql_shrink", groups(half, [4, 4, 4]), 8.0 * cells[0] / 8 ** m,
                    {}, [m - 1, m]));
    }
    out.push(pass("ql_profile", [Math.ceil(means / 16)], PROFILE_POINTS * means * 1.6e-5));
    return out;
  };

  const todo = [
    pass("ql_kernel_fill", [256, Math.ceil(bins * bins / 16384)], 7.5),
    pass("ql_first_fill", [Math.ceil(bins / 64)], 0.3),
    pass("ql_sea_fill", [256, Math.ceil(bins / 2 * (bins / 2 + 1) / 16384)], 13.0),
    pass("ql_clear", [Math.ceil(means / 64)], 0.3)];
  for (let i = 0; i < box[0]; i++) {
    todo.push(pass("ql_fill", [1, box[1], box[2]], 2.4 * TAPS ** 3 * cells[0] / box[0],
                   { first: 4 * i }));
  }
  todo.push(pass("ql_depth", groups(dims.slice(0, 2), [8, 8]), 5.0 * cells[0]));
  for (let r = 0; r < ROUNDS; r++) {
    todo.push(...column(r === 0 ? most : Math.ceil(most / 2)));
    todo.push(pass("ql_setup", box, 25.0 * cells[0]));
    if (r === 0) {
      for (let l = 1; l < levels.length; l++) {
        todo.push(pass("ql_coarsen", groups(levels[l], [4, 4, 4]), 12.0 * cells[l],
                       { level: l }));
      }
    }
    for (let n = 0; n < (r === 0 ? CYCLES : 1); n++) todo.push(...cycle());
    todo.push(...emission());
  }
  todo.push(...column(Math.ceil(most / 2)));
  const [cx, cy, cz] = cellDims;
  const [bx, by] = blockDims(cellDims);
  for (let x = 0; x < bx; x++) {
    todo.push(pass("ql_gather", groups([cz, by, 1], [4, 4, 1]),
                   cz * by * sectors * 6e-5, { first: x }));
  }
  for (let x = 0; x < cx; x += 4) {
    todo.push(pass("ql_flux", groups([cz, cy, 4], [4, 4, 4]), 4 * cz * cy * 2e-5,
                   { first: x }));
  }
  if (night) return todo;
  const [gx, gy, gz] = gridDims;
  for (let x = 0; x < gx; x += 4) {
    todo.push(pass("ql_grid", [1, Math.ceil(gy / 4), Math.ceil(gz / 4)],
                   4 * gy * gz * sectors * 3e-4, { first: x }));
  }
  return todo;
}

/** Every entry point's pipeline and layout for fields of `form` (fieldForm),
 *  by day or over the `night` city, kept for the device (programcache.js): a
 *  light made again, or another field's, compiles nothing. */
export function quickPrograms(device, form, source, night) {
  return once(device, `quicklight|${night}|${formKey(form)}`,
              () => compile(device, form, source, night));
}

async function compile(d, form, source, night) {
  const layouts = witnessLayouts(d);
  const module = d.createShaderModule({
    label: "quicklight",
    code: specializeShader(source, { ...formSwitches(form), city: night }) });
  const volume = { storageTexture: { access: "write-only", format: VOLUME_FORMAT,
                                     viewDimension: "3d" } };
  const kinds = {
    0: { buffer: { type: "uniform" } },
    9: { texture: { sampleType: "float", viewDimension: "3d" } },
    10: { sampler: { type: "filtering" } },
    11: volume, 12: volume, 13: { buffer: { type: "read-only-storage" } },
    14: volume, 19: { texture: { sampleType: "float", viewDimension: "3d" } },
    20: volume };
  const out = {};
  await Promise.all(Object.entries(USES).map(async ([name, uses]) => {
    const layout = d.createBindGroupLayout({ label: name, entries: uses.map((binding) => ({
      binding, visibility: GPUShaderStage.COMPUTE,
      ...(kinds[binding] ?? { buffer: { type: "storage" } }) })) });
    const pipeline = await d.createComputePipelineAsync({
      label: name,
      layout: d.createPipelineLayout({
        bindGroupLayouts: [layouts.scene, layouts.empty, layout] }),
      compute: { module, entryPoint: name } });
    out[name] = { layout, pipeline };
  }));
  return out;
}

export class QuickLight {
  /**
   * The quick light of `field` (a FieldOnDevice): its pipelines, and the
   * field's majorants at the light's cells, which the march is given too
   * (majorantBuf). `sources` is loadWitnessSources', `night` whether the light
   * is the night city's.
   */
  static async create(field, sources, { night = false } = {}) {
    const q = new QuickLight();
    q.field = field;
    q.night = night;
    q.device = field.device;
    q.layout = structLayout(sources.quick, "QlParams");
    q.geom = cellGeometry({ shape: field.shape, bmin: field.bmin, bmax: field.bmax,
                            periodic: field.periodic });
    const [made, bricks] = await Promise.all([
      quickPrograms(q.device, fieldForm(field), sources.quick, night),
      brickBuilder(q.device, sources.bricks, fieldForm(field), field.layouts.scene)]);
    q.programs = made;
    openAllocations(q.device);
    const buf = q.device.createBuffer({
      label: "quicklight-majorants", size: q.geom.cells * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    field.writeUniforms(0.0, 90.0);         // the nest's box
    bricks.build(field.store, q.geom.cellVoxels, buf, { scene: field });
    await closeAllocations(q.device, "the quick light's majorant grid",
                           q.geom.cells * 4 * 3, buf);
    q.majorantBuf = buf;
    q.uniformBuf = q.device.createBuffer({
      label: "quicklight-uniforms", size: UNIFORM_NBYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const wrap = field.periodic ? "repeat" : "clamp-to-edge";
    q.sampler = q.device.createSampler({
      addressModeU: wrap, addressModeV: wrap, addressModeW: "clamp-to-edge",
      magFilter: "linear", minFilter: "linear", mipmapFilter: "linear" });
    return q;
  }

  /**
   * What fill() is to make: a light that says all of what it is for and holds
   * no light yet. `phase` is the phase package the march is made with, `air`
   * witnessAir's, `margin` the clear air kept about an open field (m),
   * `windSpeed` the sea's (m/s; null for a black floor).
   */
  async outline({ sunAzimuth, sunElevation, sunIrradiance = SUN_IRRADIANCE, phase, air,
                  windSpeed, margin }) {
    const f = this.field;
    const { meta } = phase;
    if (!(sunElevation > 0)) throw new Error("the sun must be above the horizon");
    if (f.bmin[2] < 0) {
      throw new Error("the air stands on the floor at z = 0: the box must be above it");
    }
    const about = f.periodic ? 0.0 : margin;
    if (!(about >= 0)) throw new Error("an open field in air needs a margin (m)");
    const period = [0, 1].map((k) => f.bmax[k] - f.bmin[k] + 2.0 * about);
    const columns = period.map((v) =>
      Math.min(Math.max(roundHalfEven(v / GRID_M), 1), COLUMNS_MOST));
    const { ice, rain } = f.shares;
    return {
      header: null, field: null, quick: true,
      shape: f.shape, bmin: f.bmin, bmax: f.bmax, periodic: f.periodic, nested: f.nested,
      zLevels: f.zLevels, hasIce: ice, hasRain: rain, demo: null, floor: floorOf(windSpeed),
      sunAzimuth, sunElevation, sunHalfAngleDeg: meta.sun_half_angle_deg,
      sunIrradiance: [...sunIrradiance],
      cellVoxels: this.geom.cellVoxels, cellDims: this.geom.cellDims,
      phase: await describePhase(phase, f.shares),
      ice: ice ? [meta.ice.habit, meta.ice.roughness] : null, air, margin: about,
      levelDz: LEVEL_DZ, levels: LEVELS,
      airGridDims: [...columns, Math.min(LEVELS, Math.ceil(
        (f.bmax[2] + GRID_HEADROOM_M) / LEVEL_DZ))],
      airGridCell: period.map((v, k) => v / columns[k]),
      airGridLo: [f.bmin[0] - about, f.bmin[1] - about],
      photons: 0, rounds: 0, seed: 0,
      seaDown: null, flux: null, j: null, grid: null, profile: null,
    };
  }

  /** What fill() is to make of the night's three lights, the moon at an azimuth
   *  and an elevation: quicklight.py's night_outline. */
  nightOutline({ moonAzimuth, moonElevation, phase }) {
    return this.outline({
      sunAzimuth: moonAzimuth, sunElevation: moonElevation, phase,
      sunIrradiance: NIGHT_IRRADIANCE, air: NIGHT_AIR, windSpeed: null, margin: 0.0 });
  }

  /**
   * The outline `light` with its light in it. The night's is without air: what
   * there is between a cloud and the eye is the city's. `march` is the outline's
   * LightMarcher, whose grid of the optical depth toward the sun (tauTex,
   * which lies as tauLines says) and phase package's `meta` this reads. In
   * jobs of BUDGET_S on the card, or with `sharing` of what leaves the card to
   * the frames drawn meanwhile (sharedJobS). onJob(share) after every job on
   * the card and between the steps on the page; what it throws ends the
   * making, and its memory is given back. `directions` are DIRECTIONS or
   * fewer, for a light to be drawn with until a better one is made.
   */
  async fill(light, { tauTex, tauLines, meta }, { sharing = false, onJob = null,
                                                  directions = DIRECTIONS } = {}) {
    const t0 = performance.now();
    const f = this.field;
    const d = this.device;
    const dims = volumeDims(f.shape, f.bmax.map((v, k) => v - f.bmin[k]));
    const { cellDims } = light;
    const gridDims = light.airGridDims;
    const params = quickParams(this.layout, light, {
      dims, bmin: f.bmin, bmax: f.bmax, meta, shares: f.shares, tauLines,
      directions });
    const cells = product(dims);
    const every = multigridLevels(dims).reduce((n, l) => n + product(l), 0);
    const bins = MU_BINS * PHI_BINS;
    const sectors = product(directions);
    const rows = {                                                 // vec4s
      1: LEVELS * bins, 2: LEVELS * bins, 4: cells, 5: every, 6: every, 7: every,
      8: (LEVELS + 1) * (3 + sectors), 16: LEVELS * bins, 18: gridDims[2] * (sectors + 1),
      21: bins / 2 * (bins / 2 + 1) };
    openAllocations(d);
    const buffer = (label, size) => d.createBuffer({
      label: `quicklight-${label}`, size,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const buffers = Object.fromEntries(
      Object.entries(rows).map(([b, n]) => [b, buffer(b, 16 * n)]));
    buffers[3] = buffer("3", 8 * bins * bins);
    buffers[17] = buffer("17", 8 * bins);
    const volume = (label, size, more = {}) => d.createTexture({
      label, size, dimension: "3d", format: VOLUME_FORMAT,
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING |
             GPUTextureUsage.COPY_SRC, ...more });
    const emission = volume("quicklight-emission", dims, { mipLevelCount: COPIES });
    const fluxTex = volume("witness-flux", [...cellDims].reverse());
    const gridTex = this.night ? null : volume("the air's grid", gridDims);
    const around = volume("quicklight-around", blockDims(cellDims));
    const own = [...Object.values(buffers), emission, around];
    await closeAllocations(d, "the quick light", 16 * (cells + 3 * every),
                           [...own, fluxTex, gridTex].filter(Boolean));
    try {
      const shared = Object.fromEntries(
        Object.entries(buffers).map(([b, v]) => [b, { buffer: v }]));
      shared[9] = emission.createView();
      shared[10] = this.sampler;
      shared[12] = fluxTex.createView();
      shared[19] = shared[20] = around.createView();
      shared[13] = { buffer: this.majorantBuf };
      shared[14] = gridTex?.createView();
      const copies = Array.from({ length: COPIES }, (_, m) =>
        emission.createView({ baseMipLevel: m, mipLevelCount: 1 }));
      d.queue.writeBuffer(this.uniformBuf, 0,
                          f.uniforms(light.sunAzimuth, light.sunElevation));
      const scene = f.sceneGroup(tauTex.createView(), this.uniformBuf);
      const jobs = await this._run(passes(dims, cellDims, gridDims, sectors, this.night),
                                   params, shared, copies, scene, { sharing, onJob });
      const made = this.night
        ? { air: null, profile: new Float32Array(3 * light.levels) }
        : await airOf(light, new Float32Array(await this._read(buffers[1])), params,
                      this.layout, onJob);
      own.forEach((r) => r.destroy());
      return { ...light, ...made, fluxTex, gridTex, jobs,
               seconds: (performance.now() - t0) / 1000 };
    } catch (err) {
      retireAfterSubmittedWork(d, ...own, fluxTex, gridTex);
      throw err;
    }
  }

  /** Run `todo` in jobs of so much of the card's own time (fill), each sized
   *  by what the last one's cost came to in time. Resolves to the jobs'
   *  times (s). */
  async _run(todo, params, shared, copies, scene, { sharing, onJob }) {
    const d = this.device;
    const f = this.field;
    const slot = SLOT / 4;
    const blocks = new Float32Array(todo.length * slot);
    todo.forEach((p, k) => {
      const block = blocks.subarray(k * slot, k * slot + params.length);
      block.set(params);
      this.layout.write(block, p.params);
    });
    const uniforms = d.createBuffer({
      label: "quicklight-params", size: blocks.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    d.queue.writeBuffer(uniforms, 0, blocks);
    // Every pass has a bind group of its own, for its own parameters.
    const group = (p, k) => {
      const own = { ...shared, 0: { buffer: uniforms, offset: k * SLOT,
                                    size: this.layout.nbytes } };
      if (p.copies) {
        const [read, write] = p.copies;
        own[11] = copies[write];
        if (read !== null) own[9] = copies[read];
      }
      return d.createBindGroup({
        label: p.entry, layout: this.programs[p.entry].layout,
        entries: USES[p.entry].map((binding) => ({ binding, resource: own[binding] })) });
    };
    const whole = todo.reduce((s, p) => s + p.cost, 0);
    const times = [];
    let spent = 0;
    let at = 0;
    let perCost = 1e-3;                     // s per unit of cost, to begin
    let budgetS = sharing ? sharedJobS(0) : BUDGET_S;
    let from = performance.now();
    try {
      while (at < todo.length) {
        const begun = at;
        let cost = 0;
        const enc = d.createCommandEncoder({ label: "quicklight" });
        const cp = enc.beginComputePass({ label: "quicklight" });
        cp.setBindGroup(0, scene);
        cp.setBindGroup(1, f.layouts.emptyGroup);
        while (at < todo.length &&
               (at === begun || (cost + todo[at].cost) * perCost <= budgetS)) {
          const p = todo[at];
          cp.setPipeline(this.programs[p.entry].pipeline);
          cp.setBindGroup(2, group(p, at));
          cp.dispatchWorkgroups(...p.groups);
          cost += p.cost;
          at += 1;
        }
        cp.end();
        // The job's own time on the card, past what was queued before it (the
        // viewer's frames).
        const ahead = d.queue.onSubmittedWorkDone().then(() => performance.now());
        const sent = performance.now();
        d.queue.submit([enc.finish()]);
        const done = d.queue.onSubmittedWorkDone().then(() => performance.now());
        const [tAhead, tDone] = await Promise.all([ahead, done]);
        // The browser looks at the queue now and then, and may find both ends
        // at once: of the time since it was sent, at least half is taken as
        // the job's own. (Without that, a weak card's jobs came to seven times
        // their size.)
        const took = Math.max(tDone - tAhead, (tDone - sent) / 2) / 1000;
        times.push(took);
        spent += cost;
        // The kinds of pass differ: no more than 3 times quicker from one job
        // to the next.
        perCost = Math.max(took / cost, perCost / 3);
        if (sharing) budgetS = Math.min(sharedJobS((tAhead - from) / 1000), BUDGET_S);
        from = tDone;
        onJob?.(spent / whole);
      }
    } finally {
      retireAfterSubmittedWork(d, uniforms);
    }
    return times;
  }

  async _read(buffer) {
    const d = this.device;
    const staging = d.createBuffer({
      size: buffer.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = d.createCommandEncoder();
    enc.copyBufferToBuffer(buffer, 0, staging, 0, buffer.size);
    d.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const copy = staging.getMappedRange().slice(0);
    staging.destroy();
    return copy;
  }

  destroy() {
    retireAfterSubmittedWork(this.device, this.majorantBuf, this.uniformBuf);
  }
}

// The levels whose scattering airOf works out at a time: on a slow machine
// the whole is a third of a second, which a flight would show.
const LEVELS_AT_ONCE = 20;

/**
 * What the march takes from the air's radiance by level and bin, `sky`
 * (ql_sky's words, a vec4 a bin): the profile, the light the air scatters and
 * the light into the sea, as marchLightOf makes them of a bake's.
 */
async function airOf(light, sky, params, layout, onJob) {
  const { levels } = light;
  const bins = MU_BINS * PHI_BINS;
  const scale = layout.read(params, "flux_scale");
  const radiance = new Float32Array(levels * bins * 3);
  for (let i = 0; i < levels * bins; i++) {
    for (let c = 0; c < 3; c++) radiance[3 * i + c] = sky[4 * i + c] * scale;
  }
  const profile = new Float32Array(levels * 3);
  const solid = 4 * Math.PI / bins;
  for (let l = 0; l < levels; l++) {
    for (let c = 0; c < 3; c++) {
      let sum = 0;
      for (let b = 0; b < bins; b++) sum += radiance[(l * bins + b) * 3 + c];
      profile[3 * l + c] = sum * solid;
    }
  }
  const parts = [[], []];
  for (let l = 0; l < levels; l += LEVELS_AT_ONCE) {
    const n = Math.min(LEVELS_AT_ONCE, levels - l);
    airScattered(radiance.subarray(l * bins * 3, (l + n) * bins * 3), n, light.air.haze_g)
      .forEach((j, k) => parts[k].push(toHalves(j)));
    // A turn for the page: its frames, its keys.
    await new Promise((resolve) => { setTimeout(resolve, 0); });
    onJob?.(1);
  }
  const all = parts.flat();
  const j = new Uint16Array(all.reduce((n, a) => n + a.length, 0));
  let at = 0;
  for (const a of all) {
    j.set(a, at);
    at += a.length;
  }
  return { profile, j, seaDown: seaDown(radiance) };
}
