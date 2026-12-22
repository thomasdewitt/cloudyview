// What soar's own shader is drawn with on a graphics device: the layouts its
// bind groups are made to, and its pipelines, each compiled once and kept for
// the device, so the next field compiles only what no field before it needed.
//
// They come before the renderer, which is made for a field: over the night
// city nearly all the compiling is of programs the clouds have no part in
// (shader.js switchesRead), and a visitor's click is enough to begin on those
// (warmCity), the clouds still to be downloaded.

"use strict";

import { declarationsOf, only, shaderVariantKey, specFor, specializeShader,
         switchesRead } from "../shader.js";
import { PassGraph } from "../passgraph.js";
import { TABLE_ENTRIES, tablePrograms } from "../blocktable.js";

const KEPT = new WeakMap();

/** The programs of `device`, made at the first call. `shaders` is each
 *  surface's module source and `graphs` the passes of those that are traced
 *  before the march (shader.js loadShaders). */
export function programsOf(device, shaders, graphs) {
  if (!KEPT.has(device)) KEPT.set(device, new Programs(device, shaders, graphs));
  return KEPT.get(device);
}

/** Every switch off: what a program that reads none of them is compiled as. */
const PLAIN = { periodic: false, nested: false, toneMap: false, lightCache: false,
                motionGuide: false, aheadMarch: false, fineGradient: false,
                unevenLevels: false, fieldBricks: false };

/** What the compiler has against `module`, a line each. WebGPU hands back a
 *  module whether or not it is valid, and what is made of an invalid one says
 *  only that it is. */
export async function shaderErrors(module) {
  const info = await module.getCompilationInfo?.();
  return (info?.messages ?? []).filter((m) => m.type === "error").map(
    (m) => `line ${m.lineNum}:${m.linePos} — ${m.message}`);
}

/** The error of `what` that could not be made of `module`, in full. */
async function failureOf(what, module, err) {
  const said = [err?.message || err, ...await shaderErrors(module)];
  return new Error(`${what} failed to build: ${said.join("\n")}`);
}

class Programs {
  constructor(device, shaders, graphs) {
    this.device = device;
    this.shaders = shaders;
    this.graphs = graphs;
    this._declarations = new Map();   // by surface
    this.ready = new Map();
    this.pending = new Map();
    this.failed = new Map();
    this._city = null;

    const rayVis = GPUShaderStage.FRAGMENT;
    this.rayLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: rayVis, buffer: {} },
        { binding: 1, visibility: rayVis,
          texture: { sampleType: "float", viewDimension: "3d" } },
        { binding: 2, visibility: rayVis,
          sampler: { type: "filtering" } },
        { binding: 3, visibility: rayVis,
          texture: { sampleType: "float", viewDimension: "2d" } },
        { binding: 4, visibility: rayVis,
          sampler: { type: "filtering" } },
        { binding: 5, visibility: rayVis,
          texture: { sampleType: "float", viewDimension: "3d" } },
        { binding: 6, visibility: rayVis,
          sampler: { type: "filtering" } },
        { binding: 7, visibility: rayVis,
          texture: { sampleType: "float", viewDimension: "3d" } },
        { binding: 8, visibility: rayVis,
          texture: { sampleType: "float", viewDimension: "3d" } },
        // The levels' height tables (uniforms.wgsl), read with textureLoad.
        { binding: 9, visibility: rayVis,
          texture: { sampleType: "unfilterable-float", viewDimension: "2d" } },
        { binding: 10, visibility: rayVis,
          texture: { sampleType: "unfilterable-float", viewDimension: "2d" } },
        // Where the field's bricks are, when it is stored as bricks.
        { binding: 11, visibility: rayVis,
          texture: { sampleType: "uint", viewDimension: "3d" } },
      ],
    });
    // Group 1 of the march and of the passes that continue a picture: the
    // traced surface and the veil, which the march reads, and between them
    // the previous state of a pass that has one (lens water, live steam).
    // They share this one layout, so every one sets group 1: stand-ins
    // where it reads nothing.
    this.surfaceLayout = device.createBindGroupLayout({
      label: "soar-surface-layout",
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: "unfilterable-float", viewDimension: "2d" } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: "unfilterable-float", viewDimension: "2d" } },
        // The veil (uniforms.wgsl veil_buf), read by the march.
        { binding: 2, visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: "uint", viewDimension: "2d" } },
      ],
    });
    this.rayPipelineLayout = device.createPipelineLayout({
      bindGroupLayouts: [this.rayLayout, this.surfaceLayout],
    });
  }

  /** What the night city is drawn with beside the march: its passes, from the
   *  shader's manifest, and the layouts of what reads its table or its
   *  picture. */
  get city() {
    if (this._city) return this._city;
    const { device } = this;
    const buffer = (binding) => ({ binding, visibility: GPUShaderStage.FRAGMENT,
                                   buffer: { type: "read-only-storage" } });
    const tableLayout = device.createBindGroupLayout({
      label: "soar-city-table", entries: [buffer(0), buffer(1)] });
    // The picture over a layer of clouds marched for some of its pixels
    // (city/cloudlayer.wgsl) reads the surface, the veil and the layer.
    const texture = (binding, sampleType) => ({
      binding, visibility: GPUShaderStage.FRAGMENT,
      texture: { sampleType, viewDimension: "2d" } });
    const overCloudsLayout = device.createBindGroupLayout({
      label: "soar-over-clouds",
      entries: [texture(0, "unfilterable-float"), texture(2, "uint"),
                texture(7, "uint")] });
    this._city = {
      tableLayout,
      graph: new PassGraph(device, "city", this.graphs.city, this.rayLayout,
                           tableLayout),
      overCloudsLayout,
      overCloudsPipelineLayout: device.createPipelineLayout({
        bindGroupLayouts: [this.rayLayout, overCloudsLayout] }),
      // The live steam reads the picture so far and the table.
      steamPipelineLayout: device.createPipelineLayout({
        bindGroupLayouts: [this.rayLayout, this.surfaceLayout, tableLayout] }),
    };
    return this._city;
  }

  /** A module of `spec` (specializeShader's argument, and the surface) that
   *  holds these entry points alone. */
  _module(spec, entryPoints, label) {
    const { surface } = spec;
    if (!this._declarations.has(surface)) {
      this._declarations.set(surface, declarationsOf(this.shaders[surface]));
    }
    const code = specializeShader(
      only(this._declarations.get(surface), entryPoints), spec);
    return this.device.createShaderModule({ label, code });
  }

  /** What fills the city's block table (blocktable.js), or a promise of it. */
  table() {
    if (!this._table) {
      const module = this._module({ ...PLAIN, surface: "city" }, TABLE_ENTRIES,
                                  "soar-city-table");
      this._table = tablePrograms(this.device, module).catch(async (err) => {
        this._table = null;              // the next field's renderer asks afresh
        throw await failureOf("The city's table", module, err);
      });
    }
    return this._table;
  }

  /** The city's passes' pipelines, in the order they are drawn
   *  (PassGraph.draws), for fields `spec` describes: each itself, or a promise
   *  of it. No lighting method reaches these passes, and whether the picture
   *  is tone mapped they read from the block (u.tone_mapped), so one set
   *  serves every tier and the meter. */
  cityPipelines(spec) {
    return this.city.graph.draws.map((draw) => this._cityPipeline(draw, spec));
  }

  _cityPipeline({ entry, formats, layout, depthStencil }, spec) {
    return this.pipeline(entry, formats, spec, { layout, depthStencil });
  }

  /** Begin on what the night city draws with whatever the clouds over it are:
   *  its passes but the ones that read the field, and its table's programs. */
  warmCity() {
    const plain = { ...PLAIN, surface: "city" };
    const begun = this.city.graph.draws
      .filter(({ entry }) => switchesRead(entry)?.length === 0)
      .map((draw) => this._cityPipeline(draw, plain));
    // A failure is said by whoever needs the program (pipeline).
    for (const p of [...begun, this.table()]) Promise.resolve(p).catch(() => {});
  }

  /**
   * A render pipeline of the shader — entry point `entryPoint` into
   * `targetFormat`, for the specialization `spec` — as the pipeline itself
   * once it is built, or a promise of it while it is compiling (isPending
   * tells which). Every shader pipeline that can be compiled while
   * flying goes through here, so they share one cache, one key and one
   * failure rule. The key is what the entry point reads of `spec` (specFor):
   * two specializations it cannot tell apart are one program.
   *
   * Compiled with createRenderPipelineAsync, and asked for ahead of need
   * (prefetchPipelines), because the lighting method is a specialization: a
   * tier switch, a bake finishing, or a light-cache toggle can each need a
   * shader this session has not compiled yet, and a synchronous compile of
   * fs_main is a visible stall — long ones on Metal. The live loop never
   * waits on one (see drawFrame's waitForPipeline).
   *
   * A pipeline that fails to build is kept, per key, and THROWN by every
   * later request for that key — synchronously, so the frame that needs it
   * stops loudly — and never replaced by another pipeline: none would render
   * the same picture. The next field's renderer asks afresh (tryAgain). A
   * failure in a prefetch the session never uses is logged when it happens
   * and is otherwise harmless.
   *
   * Every compile is also a chance to meet a driver's compiler bugs: bug 22
   * (docs/soar-bugs.md) is Firefox+NVIDIA segfaulting on compiling a
   * specialization, and the lighting method multiplies the specializations a
   * session compiles. Prefetch is kept to the tiers a session can actually
   * reach next for that reason, not only for time.
   */
  pipeline(entryPoint, targetFormat, spec,
           { layout = this.rayPipelineLayout, depthStencil } = {}) {
    // One format, or an array of them (which may be empty) for an entry
    // point with another number of outputs.
    const formats = [].concat(targetFormat);
    const own = specFor(entryPoint, spec, PLAIN);
    const key = `${entryPoint}|${formats.join("+")}|${shaderVariantKey(own)}`;
    const ready = this.ready.get(key);
    if (ready) return ready;
    const failed = this.failed.get(key);
    if (failed) throw failed;
    let pending = this.pending.get(key);
    if (!pending) {
      const module = this._module(own, ["vs_main", entryPoint],
                                  `raymarch(${key})`);
      pending = this.device.createRenderPipelineAsync({
        label: `raymarch(${key})`,
        layout,
        vertex: { module, entryPoint: "vs_main" },
        fragment: { module, entryPoint,
                    targets: formats.map((format) => ({ format })) },
        depthStencil,
        primitive: { topology: "triangle-list" },
      }).then((pipeline) => {
        this.ready.set(key, pipeline);
        this.pending.delete(key);
        return pipeline;
      }, async (err) => {
        const failure = await failureOf(`The raymarch shader (${key})`, module, err);
        this.pending.delete(key);
        this.failed.set(key, failure);
        console.error(`soar: ${failure.message}`);
        throw failure;
      });
      this.pending.set(key, pending);
    }
    return pending;
  }

  /** Let what failed be tried again. */
  tryAgain() {
    this.failed.clear();
  }

  /** How many of the pipelines are built, and how many were asked for:
   *  [done, all]. */
  get counts() {
    const done = this.ready.size;
    return [done, done + this.pending.size];
  }
}
