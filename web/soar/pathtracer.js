// behold in the browser: the path tracer's host for the tab, the twin of
// cloudyview/soar/pathtracer.py. The shader is the same file
// (shader/pathtrace.wgsl, whose head says what it computes); this host feeds
// it the same parameters, and for the same inputs and seed it fills the same
// film. tests/renderer/test_pathtrace_browser.py holds the two to that.
//
// What differs from the Python host is how the work is cut, because a page
// must stay alive while it runs:
// - Nothing blocks. The status is copied into a buffer that is mapped with
//   mapAsync after each batch of dispatches.
// - A batch is a command buffer of dispatches sized to a time budget
//   (budgetS), from a few lanes up: batches.js. The size changes no sample.
// - Rounds may be smaller than the most one ticket counter holds (roundSpp).
//   A round's end is a checkpoint: every pixel has the same samples, the
//   sums are integers, and each sample's stream is seeded from its pixel,
//   its number and the seed. So a film read there (onCheckpoint) can be
//   carried on from (resume) with no sample changed.
// - A signal stops it after the batch in flight. The result is then the
//   film at the last round's end, with a checkpoint to carry on from; the
//   round in flight is dropped, since the samples of it that had finished
//   are the short paths.
//
// setField takes the heights of the field's levels, each read at its own, and
// trace refuses them where cloudyview.levels would not take them as the scene's
// box's. A finer field inside it, its nest, is read in its place where it lies.

"use strict";

import { BatchSize } from "./batches.js";
import { BrickBuilder, brickDims } from "./bricks.js";
import { sameCrystals } from "./crystals.js";
import { ALL_DROPLETS } from "./iceshare.js";
import { retireAfterSubmittedWork } from "./gpu.js";
import { loadPrograms, specializeShader } from "./shader.js";
import { structLayout } from "./structs.js";
import { packUniforms } from "./uniforms.js";
import { brickHeights, checkBox, heightTable, heightTableDummy,
         heightTableTexture, pairLevels, thinnest, uneven } from "./levels.js";
import { DEFAULT_OCEAN_REFLECTANCE, SURFACE_FRAME_TILES,
         UNIFORM_NBYTES } from "./constants.js";

// pathtracer.py's constants, pinned to them by test.
export const LANE_NBYTES = 128;
export const PIXEL_WORDS = 17;
export const RADIANCE_UNITS = 2 ** 28;
export const SQUARE_UNITS = 2 ** 30;
export const STATUS_WORDS = 7;
export const VIOLATION_WORDS = 20;
export const STATUS_NBYTES = 4 * (STATUS_WORDS + VIOLATION_WORDS);
export const VIOLATION_FIELDS = [
  "x", "y", "z", "sigma", "majorant", "ox", "oy", "oz", "dx", "dy", "dz",
  "t_before", "t", "t_exit", "brick_z", "brick_y", "brick_x", "mode", "pixel",
  "depth"];
export const WORKGROUP = 64;
export const DEFAULT_LANES = 1 << 20;
export const DEFAULT_SEA_RANGE_M = 1e7;
export const MAX_ROUND_TICKETS = 2 ** 31;
export const GUIDE_ROW = 262144;
export const GUIDE_STEP_VOXELS = 0.5;
export const PACK_SHARE = 0.5;
export const PACK_FLOOR = 4096;
export const PHASE_BINS = 1024;
export const SUN_HALF_ANGLE_DEG = 0.2665;
export const LUM = [0.2126, 0.7152, 0.0722];
export const COX_MUNK = [0.003, 0.00512];
export const SEA_TILE_SLOPE_VARIANCE = 0.0158;
export const WIND_RANGE_M_S = [
  (SEA_TILE_SLOPE_VARIANCE + 1e-4 - 0.003) / 0.00512, 14.0];
// radiance.SUN_IRRADIANCE: the sun above the air, W m^-2 um^-1 per channel.
export const SUN_IRRADIANCE = [1588.0, 1859.0, 1891.0];
export const PHASE_PACKAGE_SCHEMA = "cloudyview-phase-package-2";
// A batch's time on the GPU, as the host aims for it (s): well under what a
// browser or an OS lets one command buffer take before it gives up on the
// device.
export const BUDGET_S = 0.1;
/** CPython's math.radians: the degrees times one constant, rounded once. */
const radians = (deg) => deg * (Math.PI / 180.0);

/** The kinds of particle, in the order of shader/ice.wgsl. */
export const KINDS = ["liquid", "ice", "rain"];

/**
 * The phase tables the field reads, under transport.wgsl's directory, from a
 * phase package (tools/phase_package.py): pathtracer.phase_buffer's bytes
 * for the same tables. `ice` and `rain` say what the field has a share of;
 * `rests` whether the forward peak is treated (peak share > 0). Returns a
 * Float32Array of rows of four.
 */
export function phaseBuffer(pkg, { ice, rain, rests }) {
  const there = [true, ice, rain];
  return phaseBufferOf(pkg, [
    ...KINDS.map((kind, k) => (there[k] ? kind : null)),
    ...KINDS.map((kind, k) => (there[k] && rests ? `${kind}_rest` : null))]);
}

/**
 * pathtracer.phase_buffer of the package's tables named in `wanted`, table k
 * at place k of the directory, null for one absent. Raises for a name the
 * package does not have.
 */
export function phaseBufferOf(pkg, wanted) {
  const { meta, data } = pkg;
  const byName = Object.fromEntries(meta.tables.map((t) => [t.name, t]));
  for (const name of wanted) {
    if (name && !byName[name]) {
      throw new Error(`the phase package has no table "${name}"`);
    }
  }
  const headRows = 1 + wanted.length;
  let rows = headRows;
  for (const name of wanted) if (name) rows += byName[name].rows;
  if (rows >= 1 << 24) {
    throw new Error("the phase tables are too long to number in float32");
  }
  const out = new Float32Array(rows * 4);
  const head = new Uint32Array(out.buffer, 0, headRows * 4);
  head[0] = wanted.length;
  let row = headRows;
  wanted.forEach((name, k) => {
    if (!name) return;
    const t = byName[name];
    head.set([row, t.nodes, row + 2 * t.nodes], 4 * (1 + k));
    out.set(data.subarray(4 * t.row, 4 * (t.row + t.rows)), 4 * row);
    row += t.rows;
  });
  return out;
}

/**
 * What a renderer knows of the droplets, of one kind of ice crystal and of the
 * rain, from the package at `url` (phase.json, tools/phase_package.py):
 * `crystals` (crystals.js), or null for a field without ice; `rain` whether it
 * has any. See joinPhase.
 */
export async function loadPhasePackage(url, crystals, rain) {
  const get = async (at) => {
    const response = await fetch(at);
    if (!response.ok) throw new Error(`could not load ${at}: HTTP ${response.status}`);
    return response;
  };
  const index = await (await get(url)).json();
  if (index.schema !== PHASE_PACKAGE_SCHEMA || index.phase_bins !== PHASE_BINS) {
    throw new Error(`${url} is a phase package of schema ${index.schema} and ` +
                    `${index.phase_bins} bins; this host reads ` +
                    `${PHASE_PACKAGE_SCHEMA} with ${PHASE_BINS}.`);
  }
  const part = async (block) => {
    const { body } = await get(new URL(block.file, new URL(url, location.href)));
    return { ...block, data: new Float32Array(await new Response(
      body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer()) };
  };
  const ice = crystals && index.ice.find((block) => sameCrystals(block, crystals));
  if (crystals && !ice) {
    throw new Error(`${url} has no ice crystals of the kind ${JSON.stringify(crystals)}`);
  }
  return joinPhase(index, ...await Promise.all([
    part(index.liquid), ice && part(ice), rain ? part(index.rain) : null]));
}

/**
 * The droplets' tables, one kind of crystal's (or null) and the rain's (or null)
 * as one package: { meta, data }, data the rows of four of every table and
 * meta.tables their places in it, by name: "liquid", "liquid_rest" and
 * "liquid_disc", and the others' likewise.
 */
export function joinPhase({ peak_share, sun_half_angle_deg }, liquid, ice, rain) {
  const meta = { peak_share, sun_half_angle_deg, tables: [], ice: null };
  const parts = [["liquid", liquid], ["ice", ice], ["rain", rain]]
    .filter(([, part]) => part);
  let rows = 0;
  for (const [what, part] of parts) {
    if (part.data.length !== part.rows * 4) {
      throw new Error(`${part.file} holds ${part.data.length / 4} rows where its ` +
                      `package says ${part.rows}`);
    }
    for (const t of part.tables) {
      meta.tables.push({ ...t, name: t.name === "whole" ? what : `${what}_${t.name}`,
                         row: rows + t.row });
    }
    meta[`${what}_coalbedo`] = part.coalbedo;
    meta[`${what}_asymmetry`] = part.asymmetry;
    rows += part.rows;
  }
  if (ice) meta.ice = { habit: ice.habit, roughness: ice.roughness };
  const data = new Float32Array(rows * 4);
  let at = 0;
  for (const [, part] of parts) {
    data.set(part.data, at);
    at += part.data.length;
  }
  return { meta, data };
}

/**
 * The bricks' sizes and the lengths that follow from them, as the shader
 * takes them: { brickSize, nudge, guideStep }, metres. The twin of
 * pathtracer.brick_geometry: `zLevels` the levels' heights where they are
 * uneven (UNEVEN_LEVELS), null where they are even.
 */
export function brickGeometry(shape, bmin, bmax, brick, zLevels = null) {
  const voxel = [0, 1, 2].map((k) => (bmax[k] - bmin[k]) / shape[k]);
  const brickSize = voxel.map((v) => v * brick);
  let leastBrick = Math.min(...brickSize);
  let leastVoxel = Math.min(...voxel);
  if (zLevels != null) {
    const count = brickDims(shape, brick)[2];
    leastBrick = Math.min(brickSize[0], brickSize[1],
                          ...brickHeights(zLevels, brick, count));
    leastVoxel = Math.min(voxel[0], voxel[1], thinnest(zLevels));
  }
  return { brickSize, nudge: 1e-3 * leastBrick,
           guideStep: GUIDE_STEP_VOXELS * leastVoxel };
}

/** Where PathParams' members sit (structs.js Layout), from the tracer's
 *  module. */
export function paramsLayout(source) {
  return structLayout(source, "PathParams");
}

/**
 * The shader's PathParams, laid out by `layout` (paramsLayout), for one
 * render, but for the per-round tickets and
 * sample_base: { params: Float32Array, scale }. The twin of
 * pathtracer.path_params, argument for argument (camelCase); `air` is
 * pathtracer.air_numbers' object, keys as there.
 */
export function pathParams(layout, {
  shape, bmin, bmax, brick, renderSize, fov, liquidCoalbedo, iceCoalbedo,
  rainCoalbedo, peakShare, sea, windSpeed, air, sunIrradiance, escapeRadiance,
  sunHalfAngleDeg, shadowRoulette, weightRoulette, aim, sunRoulette, seed,
  steps, walk, seaRangeM, airUnshadowed, zLevels = null,
}) {
  const sun = Array.from(sunIrradiance);
  const escape = Array.from(escapeRadiance);
  if (sun.length !== 3 || escape.length !== 3 ||
      ![...sun, ...escape].every((v) => v >= 0)) {
    throw new Error("sunIrradiance and escapeRadiance are three values each, " +
                    "0 or more");
  }
  let scale = Math.max(...sun, ...escape);
  if (scale === 0) scale = 1.0;
  if (!(aim >= 0 && aim < 1)) throw new Error(`aim is in [0, 1); got ${aim}`);
  if (!(walk >= 1)) throw new Error(`walk must be at least 1 step; got ${walk}`);
  if (!(sunRoulette >= 0)) {
    throw new Error(`sunRoulette is 0 or more; got ${sunRoulette}`);
  }
  const { brickSize, nudge, guideStep } = brickGeometry(shape, bmin, bmax,
                                                         brick, zLevels);
  const [w, h] = renderSize;
  const liquid = Array.from(liquidCoalbedo);
  const [ice, rain] = [iceCoalbedo, rainCoalbedo].map(
    (c) => (c ? Array.from(c) : liquid));
  const v = {};
  v.brick_dims = brickDims(shape, brick);
  v.steps = steps;
  v.brick_size = brickSize;
  v.sun_irradiance = sun.map((x) => x / scale);
  v.sun_one_minus_cos = 2.0 * Math.sin(0.5 * radians(sunHalfAngleDeg)) ** 2;
  v.liquid_albedo = liquid.map((c) => 1.0 - c);
  v.shadow_roulette = shadowRoulette;
  v.ice_albedo = ice.map((c) => 1.0 - c);
  v.rain_albedo = rain.map((c) => 1.0 - c);
  v.seed = seed;
  v.image_size = [w, h];
  v.nudge = nudge;
  v.weight_roulette = weightRoulette;
  v.sea_range = seaRangeM ?? DEFAULT_SEA_RANGE_M;
  v.aim = aim;
  v.peak_share = peakShare;
  v.shadow_scale = 1.0 - (1.0 - (liquid[0] + liquid[1] + liquid[2]) / 3.0) * peakShare;
  v.walk = walk;
  v.sun_roulette = sunRoulette;
  v.guide_step = guideStep;
  if (sea) {
    const [lo, hi] = WIND_RANGE_M_S;
    if (!(windSpeed >= lo && windSpeed <= hi)) {
      throw new Error(`the sea needs a wind speed from ${lo.toFixed(2)} to ` +
                      `${hi} m/s (WIND_RANGE_M_S); got ${windSpeed}`);
    }
    v.sea_alpha2 = COX_MUNK[0] + COX_MUNK[1] * windSpeed;
  }
  v.pixel_angle = 2.0 * Math.tan(0.5 * radians(fov)) / w;
  v.rayleigh = air.rayleigh;
  v.rayleigh_height = air.rayleigh_height;
  v.haze_albedo = air.haze_albedo;
  v.haze = air.haze_most;
  v.escape = escape.map((x) => x / scale);
  v.haze_height = air.haze_height;
  v.haze_g = air.haze_g;
  v.haze_field = air.haze_field ? 1.0 : 0.0;
  v.air_unshadowed = airUnshadowed ? 1.0 : 0.0;
  v.brick_voxels = brick;
  return { params: layout.pack(v), scale };
}

/** The texts the tracer's two programs are joined from, under `shaderBase`
 *  (soar's shader/ folder, deployed or not). */
export async function loadTracerSources(shaderBase) {
  const s = await loadPrograms(shaderBase, ["pathtrace", "bricks"]);
  return { tracer: s.pathtrace, bricks: s.bricks };
}

export class PathTracer {
  /**
   * The tracer's pipelines on `device` (soar's, or any with the adapter's
   * storage limits: a large film or lane buffer is over the default 128 MB
   * binding). `sources` is loadTracerSources'. `periodic`: the field
   * repeats along x and y, and every scene traced must say the same.
   * `unevenLevels`: the field's levels, or its nest's, are unevenly spaced
   * (levels.js), `nested`: it has a finer field inside it, and `fieldBricks`:
   * it is stored as its bricks (fieldstore.js FieldStore's `bricks`); every
   * field set must say the same of the three.
   */
  static async create(device, sources,
                      { periodic, unevenLevels = false, nested = false,
                        fieldBricks }) {
    const t = new PathTracer();
    t.device = device;
    t.periodic = Boolean(periodic);
    t.unevenLevels = Boolean(unevenLevels);
    t.nested = Boolean(nested);
    t.fieldBricks = fieldBricks;
    const d = device;
    t.paramsLayout = paramsLayout(sources.tracer);
    const module = d.createShaderModule({
      label: "pathtrace",
      code: specializeShader(sources.tracer, { periodic: t.periodic,
                                               nested: t.nested,
                                               unevenLevels: t.unevenLevels,
                                               fieldBricks }),
    });
    const vis = GPUShaderStage.COMPUTE;
    const tex3d = { sampleType: "float", viewDimension: "3d" };
    // Group 0 as uniforms.wgsl declares it, seen from compute: soar's own
    // is the fragment stage's. The tracer reads the uniform block, the
    // field, the sea's tile and the ice fraction.
    t.sceneLayout = d.createBindGroupLayout({
      label: "pathtrace-scene",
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
        { binding: 9, visibility: vis,
          texture: { sampleType: "unfilterable-float", viewDimension: "2d" } },
        { binding: 10, visibility: vis,
          texture: { sampleType: "unfilterable-float", viewDimension: "2d" } },
        { binding: 11, visibility: vis,
          texture: { sampleType: "uint", viewDimension: "3d" } },
      ],
    });
    t.bricks = await BrickBuilder.create(
      d, sources.bricks, { periodic: t.periodic, nested: t.nested,
                           uneven: t.unevenLevels }, t.sceneLayout);
    const emptyLayout = d.createBindGroupLayout({ entries: [] });
    t.emptyGroup = d.createBindGroup({ layout: emptyLayout, entries: [] });
    const layout = (label, entries) => d.createBindGroupLayout({
      label, entries: entries.map(([binding, kind]) =>
        ({ binding, visibility: vis, ...kind })),
    });
    const uni = { buffer: { type: "uniform" } };
    const rw = { buffer: { type: "storage" } };
    const ro = { buffer: { type: "read-only-storage" } };
    t.pathLayout = layout("pathtrace-path", [
      [0, uni], [1, ro], [2, rw], [3, rw], [4, ro], [5, { texture: tex3d }],
      [7, rw], [8, ro]]);
    t.guideLayout = layout("pathtrace-guide", [[0, uni], [9, rw]]);
    t.leastLayout = layout("pathtrace-least", [[0, uni], [9, rw], [11, rw]]);
    t.packLayout = layout("pathtrace-pack", [[2, rw], [7, rw], [10, rw]]);
    const pipeline = (entryPoint, lay) => d.createComputePipelineAsync({
      label: entryPoint,
      layout: d.createPipelineLayout({
        bindGroupLayouts: [t.sceneLayout, emptyLayout, lay] }),
      compute: { module, entryPoint },
    });
    [t.stepPipeline, t.guidePipeline, t.leastPipeline, t.packPipeline] =
      await Promise.all([pipeline("pt_step", t.pathLayout),
                         pipeline("pt_guide", t.guideLayout),
                         pipeline("pt_guide_least", t.leastLayout),
                         pipeline("pt_pack", t.packLayout)]);

    t.uniformBuf = d.createBuffer({
      label: "pathtrace-uniforms", size: UNIFORM_NBYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    t.paramsBuf = d.createBuffer({
      label: "pathtrace-params", size: t.paramsLayout.nbytes,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const linear = { magFilter: "linear", minFilter: "linear" };
    // Texture axes: u is the field's z, v its y, w its x (renderer.js).
    t.clampSampler = d.createSampler({
      addressModeU: "clamp-to-edge", addressModeV: "clamp-to-edge",
      addressModeW: "clamp-to-edge", ...linear });
    t.wrapSampler = d.createSampler({
      addressModeU: "clamp-to-edge", addressModeV: "repeat",
      addressModeW: "repeat", ...linear });
    t.oceanSampler = d.createSampler({
      addressModeU: "repeat", addressModeV: "repeat", ...linear,
      mipmapFilter: "linear" });
    t.dummy3d = d.createTexture({
      label: "pathtrace-dummy-3d", size: [1, 1, 1], dimension: "3d",
      format: "r16float",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    d.queue.writeTexture({ texture: t.dummy3d }, new Uint16Array([0]),
                         { bytesPerRow: 2, rowsPerImage: 1 }, [1, 1, 1]);
    t.dummy2d = d.createTexture({
      label: "pathtrace-dummy-2d", size: [1, 1, 1], dimension: "2d",
      format: "rgba16float",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    d.queue.writeTexture({ texture: t.dummy2d }, new Uint16Array(4),
                         { bytesPerRow: 8, rowsPerImage: 1 }, [1, 1, 1]);
    t.dummyBuf = d.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE });
    t.field = null;
    t.phase = null;
    t.oceanView = null;
    t.guide = null;
    return t;
  }

  /**
   * The field: `store` its extinction as it is stored (fieldbricks.js
   * FieldStore), `zLevels` the heights of its levels, each read at its own
   * (levels.js), `shares` what it is made of but droplets (iceshare.js), and `brick`
   * the voxels a side of the majorant grid's bricks, which are not the
   * store's. The majorants are built here, on the GPU.
   *
   * `nest` is a finer field inside it, or null: { view, shape, bmin, bmax,
   * zLevels }, as FieldOnDevice's (lightbake.js). It scatters with the outer
   * one's shares of ice and rain. The majorants are of both, so they depend on where it
   * lies: `box` is then the outer field's { bmin, bmax }, and a scene traced
   * must have the same two boxes.
   */
  setField({ store, zLevels, shares = ALL_DROPLETS, brick = 4, nest = null,
             box = null }) {
    const { shape } = store;
    if (!zLevels || zLevels.length !== shape[2]) {
      throw new Error(`the field has ${shape[2]} levels and ` +
                      `${zLevels?.length ?? "no"} heights (zLevels) were given`);
    }
    if (Boolean(nest) !== this.nested) {
      throw new Error(`the field has ${nest ? "a" : "no"} nest and this ` +
                      `PathTracer was made with nested ${this.nested}`);
    }
    if (nest && !box) {
      throw new Error("a nest needs the box of the field it lies in");
    }
    const [pairZ, nestZ] = nest
      ? pairLevels({ shape, ...box, zLevels, nest })
      : [uneven(zLevels) ? zLevels : null, null];
    const isUneven = pairZ !== null;
    if (isUneven !== this.unevenLevels) {
      throw new Error(`the field's levels are ${isUneven ? "uneven" : "even"} ` +
                      `and this PathTracer was made with unevenLevels ` +
                      `${this.unevenLevels}`);
    }
    if (store.bricks !== this.fieldBricks) {
      throw new Error(`the field is stored ${store.bricks ? "as bricks" : "whole"} ` +
                      `and this PathTracer was made with fieldBricks ` +
                      `${this.fieldBricks}`);
    }
    const d = this.device;
    if (this.field) {
      retireAfterSubmittedWork(d, this.field.majorants, this.field.levelZ,
                               this.field.nestLevelZ);
    }
    if (this.guide) retireAfterSubmittedWork(d, this.guide.buffer);
    this.guide = null;
    const table = (z, label) => (z ? heightTableTexture(d, heightTable(z), label)
                                   : heightTableDummy(d));
    this.field = { store, shape: [...shape], zLevels: [...zLevels],
                   shares, brick, nest,
                   box: nest && { bmin: [...box.bmin], bmax: [...box.bmax] },
                   brickDims: brickDims(shape, brick), majorants: null,
                   levelZ: table(pairZ, "pathtrace-level-z"),
                   nestLevelZ: table(nestZ, "pathtrace-nest-level-z") };
    let scene = null;
    if (nest) {
      this._writeBoxes();
      const voxel = ({ bmin, bmax }, n) =>
        [0, 1, 2].map((k) => (bmax[k] - bmin[k]) / n[k]);
      scene = { voxel: voxel(box, shape), nestVoxel: voxel(nest, nest.shape),
                sceneGroup: () => this._sceneGroup(false) };
    }
    this.field.majorants = this.bricks.build(store, brick, null, { scene });
  }

  /** The uniform block with the field's box and its nest's, which is all of it
   *  that the majorants are made by. */
  _writeBoxes() {
    const { box, nest, store } = this.field;
    const state = {
      ...box, periodic: this.periodic, nested: true, nestBmin: nest.bmin,
      nestBmax: nest.bmax, oceanZ: 0.0, oceanEnabled: false,
      oceanReflectance: DEFAULT_OCEAN_REFLECTANCE, oceanFifDx: 0.1,
      oceanTileExtent: 102.4, surfacePeriodM: SURFACE_FRAME_TILES.ocean * 102.4,
      oceanMaxLod: 10, clockPeriodS: null, fieldShape: store.shape };
    this.device.queue.writeBuffer(this.uniformBuf, 0, packUniforms(state, {
      camera: { position: box.bmin, azimuth: 0.0, elevation: 0.0, fov: 40.0 },
      outputSize: [64, 64], renderSize: [64, 64],
      sunAzimuth: 0.0, sunElevation: 90.0 }));
  }

  /** Throw unless the scene has the nest this field was set with, or none, and
   *  both boxes where they were: the majorants are of both. */
  _requireBoxes(state) {
    const { nest, box } = this.field;
    if (Boolean(state.nested) !== Boolean(nest)) {
      throw new Error(`the scene has ${state.nested ? "a" : "no"} nest, and the ` +
                      `field was set with ${nest ? "one" : "none"}`);
    }
    if (!nest) return;
    const same = (a, b) => a.every((v, k) => Math.abs(v - b[k]) <= 1e-6);
    if (!same(state.bmin, box.bmin) || !same(state.bmax, box.bmax) ||
        !same(state.nestBmin, nest.bmin) || !same(state.nestBmax, nest.bmax)) {
      throw new Error("the field and its nest were set for other boxes than " +
                      "the scene's");
    }
  }

  /** The sea's wave tile (soar's scene.oceanView), for scenes with the sea. */
  setOcean(oceanView) {
    this.oceanView = oceanView;
  }

  /**
   * What the cloud scatters with: a phase package (loadPhasePackage), and
   * the share of the forward peak treated apart, 0 to follow the peak
   * literally or the package's own share.
   */
  setPhase(pkg, { peakShare }) {
    if (peakShare !== 0 && peakShare !== pkg.meta.peak_share) {
      throw new Error(`this package's rests are for a peak share of ` +
                      `${pkg.meta.peak_share}; got ${peakShare}`);
    }
    if (this.phase?.pkg === pkg && this.phase.peakShare === peakShare) return;
    if (this.phase) retireAfterSubmittedWork(this.device, ...this.phase.buffers.values());
    this.phase = { pkg, peakShare, buffers: new Map() };
  }

  _phaseBuffer({ ice, rain }) {
    const key = ["liquid", ...(ice ? ["ice"] : []), ...(rain ? ["rain"] : [])].join("-");
    let buf = this.phase.buffers.get(key);
    if (!buf) {
      const rows = phaseBuffer(this.phase.pkg,
                               { ice, rain, rests: this.phase.peakShare > 0 });
      buf = this.device.createBuffer({
        label: `pathtrace-phase-${key}`, size: rows.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      this.device.queue.writeBuffer(buf, 0, rows);
      this.phase.buffers.set(key, buf);
    }
    return buf;
  }

  /** The majorant grid as the walk reads it, [bx, by, bz] float32 in
   *  bricks.wgsl's order: a majorant (m^-1), or minus the empty reach. */
  async majorants() {
    return new Float32Array(await this._read(this.field.majorants));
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

  _sceneGroup(sea) {
    const f = this.field;
    if (sea && !this.oceanView) {
      throw new Error("the scene has the sea: call setOcean() first");
    }
    return this.device.createBindGroup({
      label: "pathtrace-scene",
      layout: this.sceneLayout,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf } },
        { binding: 1, resource: f.store.view },
        { binding: 2, resource: this.clampSampler },
        { binding: 3, resource: sea ? this.oceanView : this.dummy2d.createView() },
        { binding: 4, resource: this.oceanSampler },
        { binding: 5, resource: f.nest?.view ?? this.dummy3d.createView() },
        { binding: 6, resource: this.wrapSampler },
        { binding: 7, resource: this.dummy3d.createView() },
        { binding: 8, resource: f.shares.view ?? this.dummy3d.createView() },
        { binding: 9, resource: f.levelZ.createView() },
        { binding: 10, resource: f.nestLevelZ.createView() },
        { binding: 11, resource: f.store.indexView },
      ],
    });
  }

  /** The sun's guide for this box and sun: pt_guide, then pt_guide_least.
   *  The uniforms and parameters must be written first. */
  _sunGuide(state, view, sceneGroup) {
    const key = JSON.stringify([state.bmin, state.bmax, view.sunAzimuth,
                                view.sunElevation]);
    if (this.guide && this.guide.key === key) return this.guide.buffer;
    const d = this.device;
    const [bx, by, bz] = this.field.brickDims;
    const corners = (bx + 1) * (by + 1) * (bz + 1);
    const bricks = bx * by * bz;
    const out = d.createBuffer({ label: "pathtrace-guide-corners",
                                 size: corners * 4, usage: GPUBufferUsage.STORAGE });
    const least = d.createBuffer({ label: "pathtrace-guide", size: bricks * 4,
                                   usage: GPUBufferUsage.STORAGE |
                                          GPUBufferUsage.COPY_SRC });
    const params = { buffer: this.paramsBuf };
    const guideGroup = d.createBindGroup({ layout: this.guideLayout, entries: [
      { binding: 0, resource: params }, { binding: 9, resource: { buffer: out } }] });
    const leastGroup = d.createBindGroup({ layout: this.leastLayout, entries: [
      { binding: 0, resource: params }, { binding: 9, resource: { buffer: out } },
      { binding: 11, resource: { buffer: least } }] });
    const enc = d.createCommandEncoder({ label: "pathtrace-guide" });
    for (const [pipe, group, count] of [[this.guidePipeline, guideGroup, corners],
                                        [this.leastPipeline, leastGroup, bricks]]) {
      const cp = enc.beginComputePass();
      cp.setPipeline(pipe);
      cp.setBindGroup(0, sceneGroup);
      cp.setBindGroup(1, this.emptyGroup);
      cp.setBindGroup(2, group);
      cp.dispatchWorkgroups(Math.min(Math.ceil(count / WORKGROUP),
                                     GUIDE_ROW / WORKGROUP),
                            Math.ceil(count / GUIDE_ROW), 1);
      cp.end();
    }
    d.queue.submit([enc.finish()]);
    retireAfterSubmittedWork(d, out);
    if (this.guide) retireAfterSubmittedWork(d, this.guide.buffer);
    this.guide = { key, buffer: least };
    return least;
  }

  /**
   * Trace `spp` samples in every pixel. `opts`:
   *   state, view — the scene and the view, as packUniforms takes them, the
   *     block's field row aside, which is setField's;
   *   air — pathtracer.air_numbers' object, and with haze_field on,
   *     hazeShare: { data: Uint16Array of halves, shape: [hx, hy, hz] },
   *     stored (hz, hy, hx) as Air.haze_share() is;
   *   windSpeed — m/s, needed where the scene has the sea;
   *   sunIrradiance (SUN_IRRADIANCE), sunHalfAngleDeg, shadowRoulette,
   *   weightRoulette, aim, sunRoulette, seed, steps, walk, lanes,
   *   seaRangeM, escapeRadiance, airUnshadowed — as pathtracer.py's render;
   *   roundSpp — the most samples a pixel takes in one round, or a function
   *     that says so at each round's start, given { traced }: when the round
   *     before it had its last sample (performance.now(), s);
   *   budgetS — a batch's time on the GPU (BUDGET_S);
   *   onProgress({ samples, total, seconds }) — after every batch;
   *   signal — an AbortSignal: stops after the batch in flight;
   *   onCheckpoint({ film, pixelWords, base, spp, key }) — awaited at each
   *     round's end but the last: the film's words and how many a pixel has
   *     (PIXEL_WORDS), the samples each pixel has (base), and what the
   *     trace must match to carry it on; resume — one of those, or a
   *     stopped result's checkpoint, to carry on from.
   * Returns what pathtracer.py's PathTraceResult holds, flat arrays in
   * pixel order, and `film`, the film's words. `spp` is the samples each
   * pixel has: all of them where `complete`, else those to the last round's
   * end before the stop, with `checkpoint` to resume from (none, and no
   * film, where no round had ended).
   */
  async trace(spp, opts) {
    const {
      state, view, air, hazeShare = null, windSpeed = null,
      sunIrradiance = SUN_IRRADIANCE, sunHalfAngleDeg = SUN_HALF_ANGLE_DEG,
      shadowRoulette = 0.1, weightRoulette = 0.1, aim = 0.0,
      sunRoulette = 0.3, seed = 0, steps = 64, walk = 4,
      lanes: lanesWanted = DEFAULT_LANES, seaRangeM = null,
      escapeRadiance = [0.0, 0.0, 0.0], airUnshadowed = false,
      roundSpp = null, budgetS = BUDGET_S, onProgress = null, signal = null,
      onCheckpoint = null, resume = null,
    } = opts;
    const d = this.device;
    if (!this.field) throw new Error("call setField() before trace()");
    if (!this.phase) throw new Error("call setPhase() before trace()");
    this._requireBoxes(state);
    if (Boolean(state.periodic) !== this.periodic) {
      throw new Error(`the scene is ${state.periodic ? "" : "not "}periodic and ` +
                      `this PathTracer was made with periodic ${this.periodic}`);
    }
    if (state.bmin[2] < state.oceanZ) {
      throw new Error(`the cloud's box starts below the floor (z = ` +
                      `${state.oceanZ}): the shader takes everything under ` +
                      "the floor to be outside the scene");
    }
    if (!(Number.isInteger(spp) && spp >= 1)) {
      throw new Error(`spp is a whole number, 1 or more; got ${spp}`);
    }
    const f = this.field;
    checkBox(f.zLevels, state.bmin[2], state.bmax[2], f.shape[2]);
    const meta = this.phase.pkg.meta;
    const [w, h] = view.renderSize;
    const pixels = w * h;
    if (pixels > MAX_ROUND_TICKETS) {
      throw new Error(`an image of ${pixels} pixels is more than one round's ` +
                      `${MAX_ROUND_TICKETS} tickets`);
    }
    const sea = Boolean(state.oceanEnabled);
    const { params, scale } = pathParams(this.paramsLayout, {
      shape: f.shape, bmin: state.bmin, bmax: state.bmax, brick: f.brick,
      renderSize: [w, h], fov: view.camera.fov,
      liquidCoalbedo: meta.liquid_coalbedo,
      iceCoalbedo: f.shares.ice ? meta.ice_coalbedo : null,
      rainCoalbedo: f.shares.rain ? meta.rain_coalbedo : null,
      peakShare: this.phase.peakShare, sea, windSpeed, air, sunIrradiance,
      escapeRadiance, sunHalfAngleDeg, shadowRoulette, weightRoulette, aim,
      sunRoulette, seed, steps, walk, seaRangeM, airUnshadowed,
      zLevels: this.unevenLevels ? f.zLevels : null,
    });
    const lanes = Math.min(Math.max(Math.ceil(lanesWanted / WORKGROUP), 1),
                           65535) * WORKGROUP;
    const uniforms = packUniforms({ ...state, fieldShape: f.store.shape },
                                  view);
    d.queue.writeBuffer(this.uniformBuf, 0, uniforms);
    const sceneGroup = this._sceneGroup(sea);

    const temporary = [];
    let hazeView = this.dummy3d.createView();
    if (air.haze_field) {
      if (!hazeShare) {
        throw new Error("the air's haze follows a field: pass hazeShare");
      }
      const [hx, hy, hz] = hazeShare.shape;
      const tex = d.createTexture({
        label: "pathtrace-haze", size: [hz, hy, hx], dimension: "3d",
        format: "r16float",
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
      d.queue.writeTexture({ texture: tex }, hazeShare.data,
                           { bytesPerRow: hz * 2, rowsPerImage: hy }, [hz, hy, hx]);
      hazeView = tex.createView();
      temporary.push(tex);
    }
    let sunTau = this.dummyBuf;
    if (sunRoulette > 0) {
      d.queue.writeBuffer(this.paramsBuf, 0, params);
      sunTau = this._sunGuide(state, view, sceneGroup);
    }

    const rw = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC |
               GPUBufferUsage.COPY_DST;
    // New buffers are zero: every lane at PT_NEW, an empty film and the
    // ticket counter at its start. Two lane buffers: the one being stepped,
    // and the one the lanes in flight are packed into for the tail.
    const laneBufs = [0, 1].map((k) => d.createBuffer({
      label: `pathtrace-lanes-${k}`, size: lanes * LANE_NBYTES, usage: rw }));
    const film = d.createBuffer({ label: "pathtrace-film",
                                  size: pixels * PIXEL_WORDS * 4, usage: rw });
    const status = d.createBuffer({ label: "pathtrace-status",
                                    size: STATUS_NBYTES, usage: rw });
    const statusRead = d.createBuffer({
      label: "pathtrace-status-read", size: STATUS_NBYTES,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    temporary.push(...laneBufs, film, status, statusRead);
    const phaseBuf = this._phaseBuffer(f.shares);
    const pathGroups = laneBufs.map((buf) => d.createBindGroup({
      label: "pathtrace-path", layout: this.pathLayout, entries: [
        { binding: 0, resource: { buffer: this.paramsBuf } },
        { binding: 1, resource: { buffer: f.majorants } },
        { binding: 2, resource: { buffer: buf } },
        { binding: 3, resource: { buffer: film } },
        { binding: 4, resource: { buffer: phaseBuf } },
        { binding: 5, resource: hazeView },
        { binding: 7, resource: { buffer: status } },
        { binding: 8, resource: { buffer: sunTau } },
      ] }));
    const packGroups = [0, 1].map((k) => d.createBindGroup({
      label: "pathtrace-pack", layout: this.packLayout, entries: [
        { binding: 2, resource: { buffer: laneBufs[k] } },
        { binding: 7, resource: { buffer: status } },
        { binding: 10, resource: { buffer: laneBufs[1 - k] } },
      ] }));

    // A checkpoint carries on only the trace it came from: everything the
    // shader is handed must be the same but the round's tickets, its first
    // sample and the rounds a dispatch takes.
    const key = checkpointKey(uniforms, params, this.paramsLayout);
    let base = 0;
    if (resume) {
      // A film laid out otherwise would be read wrong; a checkpoint from
      // before the squared luminance took three words says no pixelWords.
      if (resume.pixelWords !== PIXEL_WORDS) {
        throw new Error(
          `the checkpoint's film has ${resume.pixelWords ?? 16} words a ` +
          `pixel and this tracer's has ${PIXEL_WORDS}, so it cannot be ` +
          "carried on: start the render again");
      }
      if (resume.key !== key) {
        throw new Error("the checkpoint is of another scene, view or set of " +
                        "parameters than this trace");
      }
      if (resume.film.length !== pixels * PIXEL_WORDS ||
          !(resume.base > 0 && resume.base < spp)) {
        throw new Error(`a checkpoint at ${resume.base} samples cannot be ` +
                        `carried on to ${spp}`);
      }
      d.queue.writeBuffer(film, 0, resume.film);
      base = resume.base;
    }
    // Where a stop is possible, the film as it stood at the last round's
    // end: what a stop returns. A round stopped part way through holds the
    // samples that happened to finish first, the short paths, and a
    // different number in each pixel, so it is not kept.
    let saved = null;
    const keep = () => {
      if (!signal || base === 0 || base === spp) return;
      if (!saved) {
        saved = d.createBuffer({ label: "pathtrace-film-checkpoint",
                                 size: film.size, usage: rw });
        temporary.push(saved);
      }
      const enc = d.createCommandEncoder();
      enc.copyBufferToBuffer(film, 0, saved, 0, film.size);
      d.queue.submit([enc.finish()]);
    };
    keep();
    const readStatus = async () => {
      await statusRead.mapAsync(GPUMapMode.READ);
      const words = new Uint32Array(statusRead.getMappedRange().slice(0));
      statusRead.unmap();
      return words;
    };
    const total = pixels * spp;
    const roundMost = Math.floor(MAX_ROUND_TICKETS / pixels);
    const samplesOfRound = typeof roundSpp === "function" ? roundSpp
      : () => roundSpp ?? Infinity;
    let traced = null;
    const batch = new BatchSize({ budgetS, lanesMost: lanes, workgroup: WORKGROUP,
                                  stepsMost: steps });
    let lanesUsed = 0;
    let dispatches = 0;
    let totalSteps = 0;
    let violation = null;
    let cur = 0;
    const tStart = performance.now();
    let first = true;
    while (base < spp && !signal?.aborted) {
      const perRound = samplesOfRound({ traced });
      if (!(perRound >= 1)) throw new Error(`roundSpp is 1 or more; got ${perRound}`);
      const thisRound = Math.min(spp - base, roundMost, perRound);
      const tickets = pixels * thisRound;
      batch.beginRound();
      this.paramsLayout.write(params, { tickets, sample_base: base,
                                        steps: batch.steps });
      d.queue.writeBuffer(this.paramsBuf, 0, params);
      if (!first) {
        // Every lane is at rest (PT_DONE) and the counter past its end:
        // both start again from zero. The film goes on.
        const enc = d.createCommandEncoder();
        enc.clearBuffer(laneBufs[cur]);
        enc.clearBuffer(status);
        d.queue.submit([enc.finish()]);
      }
      first = false;
      let begun = batch.lanes;          // the lanes that have had a dispatch
      let stepped = begun;              // and those that get the next
      let spareLanes = 0;
      let got = 0;
      let roundSteps = 0;
      while (got < tickets) {
        const t0 = performance.now();
        const enc = d.createCommandEncoder({ label: "pathtrace-batch" });
        const cp = enc.beginComputePass();
        cp.setPipeline(this.stepPipeline);
        cp.setBindGroup(0, sceneGroup);
        cp.setBindGroup(1, this.emptyGroup);
        cp.setBindGroup(2, pathGroups[cur]);
        for (let k = 0; k < batch.dispatches; k++) {
          cp.dispatchWorkgroups(Math.ceil(stepped / WORKGROUP), 1, 1);
        }
        cp.end();
        enc.copyBufferToBuffer(status, 0, statusRead, 0, STATUS_NBYTES);
        d.queue.submit([enc.finish()]);
        const words = await readStatus();
        const resting = words[1];
        got = words[2];
        roundSteps = words[4] + words[5] * 2 ** 32;
        if (words[6] && violation === null) {
          const v = new Float32Array(words.buffer, 4 * STATUS_WORDS, VIOLATION_WORDS);
          violation = Object.fromEntries(VIOLATION_FIELDS.map((k, i) => [k, v[i]]));
        }
        dispatches += batch.dispatches;
        lanesUsed = Math.max(lanesUsed, begun);
        const took = (performance.now() - t0) / 1000;
        onProgress?.({ samples: pixels * base + got, total,
                       seconds: (performance.now() - tStart) / 1000 });
        if (signal?.aborted) break;
        batch.took(took, resting === 0);
        if (resting === 0) stepped = begun = batch.lanes;
        if (batch.steps !== this.paramsLayout.read(params, "steps")) {
          this.paramsLayout.write(params, { steps: batch.steps });
          d.queue.writeBuffer(this.paramsBuf, 0, params);
        }
        // The tail: pack the lanes in flight into the other buffer and step
        // only those.
        const flying = begun + spareLanes - resting;
        if (got < tickets && stepped > PACK_FLOOR && flying <= PACK_SHARE * stepped) {
          d.queue.writeBuffer(status, 12, new Uint32Array([0]));
          const penc = d.createCommandEncoder({ label: "pathtrace-pack" });
          penc.clearBuffer(laneBufs[1 - cur]);
          const pp = penc.beginComputePass();
          pp.setPipeline(this.packPipeline);
          pp.setBindGroup(0, sceneGroup);
          pp.setBindGroup(1, this.emptyGroup);
          pp.setBindGroup(2, packGroups[cur]);
          pp.dispatchWorkgroups(Math.ceil(stepped / WORKGROUP), 1, 1);
          pp.end();
          penc.copyBufferToBuffer(status, 0, statusRead, 0, STATUS_NBYTES);
          d.queue.submit([penc.finish()]);
          const packed = (await readStatus())[3];
          if (packed !== flying) {
            throw new Error(`packed ${packed} lanes where ${flying} were in flight`);
          }
          cur = 1 - cur;
          // The last workgroup's lanes past the packed ones are zero, PT_NEW:
          // each finds the tickets gone and is one more lane at rest.
          stepped = Math.ceil(packed / WORKGROUP) * WORKGROUP;
          spareLanes += stepped - packed;
        }
      }
      totalSteps += roundSteps;
      if (got < tickets) break;           // stopped part way through
      base += thisRound;
      traced = performance.now() / 1000;
      keep();
      if (onCheckpoint && base < spp) {
        await onCheckpoint({ film: new Uint32Array(await this._read(film)),
                       pixelWords: PIXEL_WORDS, base, spp, key });
      }
    }
    const seconds = (performance.now() - tStart) / 1000;
    const complete = base === spp;
    // What the result holds: every sample, or the last round's end before a
    // stop, or nothing where no round ended.
    const from = complete ? film : saved;
    const words = base > 0 ? new Uint32Array(await this._read(from)) : null;
    retireAfterSubmittedWork(d, ...temporary);
    return {
      ...(words ? resolveFilm(words, pixels, scale) : {}),
      film: words, spp: base, complete, width: w, height: h, scale, violation,
      seconds, dispatches, steps: totalSteps, lanes: lanesUsed, uniforms, params,
      checkpoint: !complete && words
        ? { film: words, pixelWords: PIXEL_WORDS, base, spp, key } : null,
    };
  }

  destroy() {
    const live = [this.field?.majorants, this.field?.levelZ, this.field?.nestLevelZ,
                  this.guide?.buffer, this.uniformBuf,
                  this.paramsBuf, this.dummy3d, this.dummy2d, this.dummyBuf,
                  ...(this.phase ? this.phase.buffers.values() : [])];
    retireAfterSubmittedWork(this.device, ...live);
  }
}

/** What a checkpoint must match to be carried on: the uniform block, and
 *  the parameters but for the round's tickets, its first sample and the
 *  steps a dispatch takes, which change no sample. */
export function checkpointKey(uniforms, params, layout) {
  const still = params.slice();
  layout.write(still, { steps: 0, tickets: 0, sample_base: 0 });
  const p = new Uint32Array(still.buffer);
  const u = new Uint32Array(uniforms.buffer, uniforms.byteOffset,
                            uniforms.byteLength / 4);
  return `${Array.from(u).join(",")};${Array.from(p).join(",")}`;
}

/**
 * The film's words as pathtracer.py reads them: per pixel the mean radiance
 * (three channels, times `scale`), the samples, the standard error of the
 * mean luminance, and the counts. Flat arrays in pixel order. The standard
 * error can be too small in one render at few samples (pathtracer.py's
 * PathTraceResult says where it holds), and nothing in the app shows it.
 */
export function resolveFilm(words, pixels, scale) {
  const mean = new Float64Array(pixels * 3);
  const samples = new Uint32Array(pixels);
  const luminanceSe = new Float64Array(pixels);
  const scatterings = new Float64Array(pixels);
  const pathTentatives = new Float64Array(pixels);
  const shadowTentatives = new Float64Array(pixels);
  let violations = 0;
  for (let p = 0; p < pixels; p++) {
    const o = p * PIXEL_WORDS;
    const wide = (k) => words[o + k] + words[o + k + 1] * 2 ** 32;
    const n = words[o + 9];
    samples[p] = n;
    let lum = 0;
    for (let c = 0; c < 3; c++) {
      const m = wide(2 * c) / RADIANCE_UNITS / n;
      mean[3 * p + c] = m * scale;
      lum += m * LUM[c];
    }
    // The squares are 96 bits: the third word counts 2^64.
    const squares = (wide(6) + words[o + 8] * 2 ** 64) / SQUARE_UNITS;
    const variance = Math.max(squares / n - lum * lum, 0.0) *
                     n / Math.max(n - 1, 1);
    luminanceSe[p] = Math.sqrt(variance / n) * scale;
    scatterings[p] = wide(10);
    pathTentatives[p] = wide(12);
    shadowTentatives[p] = wide(14);
    violations += words[o + 16];
  }
  return { mean, samples, luminanceSe, scatterings, pathTentatives,
           shadowTentatives, violations };
}
