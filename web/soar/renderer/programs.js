// What the renderer draws itself, beside witness's march (marchprograms.js),
// on a graphics device: the night city, the clouds over it, and the water on
// the lens. The layouts their bind groups are made to, and their pipelines,
// each compiled once and kept for the device, so the next field compiles only
// what no field before it needed.
//
// They come before the renderer, which is made for a field: over the night
// city nearly all the compiling is of programs the clouds have no part in
// (shader.js switchesRead), and a visitor's click is enough to begin on those
// (warmCity), the clouds still to be downloaded.

"use strict";

import { declarationsOf, formSwitches, only, shaderVariantKey, specFor,
         specializeShader, switchesRead } from "../shader.js";
import { PassGraph } from "../passgraph.js";
import { TABLE_ENTRIES, tablePrograms } from "../blocktable.js";
import { witnessLayouts } from "../lightbake.js";
import { screenLayoutOf } from "../marchprograms.js";
import { GUIDE_FORMAT } from "../reproject.js";
import { ACCUM_FORMAT, CLOUD_LAYER_FORMAT, SAMPLE_FORMAT, SURFACE_FORMAT } from "./formats.js";

const KEPT = new WeakMap();

/** The programs of `device`, made at the first call from what loadShaders
 *  (shader.js) gives. */
export function programsOf(device, shaders) {
  if (!KEPT.has(device)) KEPT.set(device, new Programs(device, shaders));
  return KEPT.get(device);
}

/** Every switch off: what a program that reads none of them is compiled as. */
const PLAIN = { periodic: false, nested: false, toneMap: false, motionGuide: false,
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

/** A 2D texture a fragment shader reads with textureLoad. */
const texture = (binding, sampleType) => ({
  binding, visibility: GPUShaderStage.FRAGMENT,
  texture: { sampleType, viewDimension: "2d" } });

class Programs {
  constructor(device, { modules, graph }) {
    this.device = device;
    this.modules = modules;
    this._graph = graph;
    this._declarations = new Map();   // by program
    this.ready = new Map();
    this.pending = new Map();
    this.failed = new Map();
    this._city = null;
    // Group 0 is witness's march's: the uniform block, the field and what it
    // stands on.
    this.sceneLayout = witnessLayouts(device).scene;
    // Group 1 of the passes that continue a picture, the lens's water and the
    // live steam: how far the city is, and the picture or the state so far.
    this.surfaceLayout = device.createBindGroupLayout({
      label: "soar-surface-layout",
      entries: [texture(0, "unfilterable-float"), texture(1, "unfilterable-float")],
    });
    this.lensLayout = device.createPipelineLayout({
      bindGroupLayouts: [this.sceneLayout, this.surfaceLayout] });
  }

  /** What the night city is drawn with beside the march: its passes, from the
   *  shader's manifest, and the layouts of what reads its table or its
   *  picture. */
  get city() {
    if (this._city) return this._city;
    const { device, sceneLayout } = this;
    const buffer = (binding) => ({ binding, visibility: GPUShaderStage.FRAGMENT,
                                   buffer: { type: "read-only-storage" } });
    const tableLayout = device.createBindGroupLayout({
      label: "soar-city-table", entries: [buffer(0), buffer(1)] });
    // The march through the clouds reads how far the city is, and its light at
    // group 2; the picture over them reads the city, its veil and what the
    // march left (city/cloudlayer.wgsl), and no light, whose textures would be
    // more with these than a stage may have.
    const underCloudsLayout = device.createBindGroupLayout({
      label: "soar-under-clouds", entries: [texture(0, "unfilterable-float")] });
    const overCloudsLayout = device.createBindGroupLayout({
      label: "soar-over-clouds",
      entries: [texture(0, "unfilterable-float"), texture(2, "uint"),
                texture(7, "uint")] });
    const pipelineLayout = (...bindGroupLayouts) =>
      device.createPipelineLayout({ bindGroupLayouts });
    this._city = {
      tableLayout,
      graph: new PassGraph(device, "city", this._graph, sceneLayout, tableLayout),
      underCloudsLayout, overCloudsLayout,
      cloudsPipelineLayout: pipelineLayout(
        sceneLayout, underCloudsLayout, screenLayoutOf(device, { sea: false })),
      picturePipelineLayout: pipelineLayout(sceneLayout, overCloudsLayout),
      // The live steam reads the picture so far and the table.
      steamPipelineLayout: pipelineLayout(sceneLayout, this.surfaceLayout, tableLayout),
    };
    return this._city;
  }

  /** A module of `spec` (specializeShader's argument, and the program) that
   *  holds these entry points alone. */
  _module(spec, entryPoints, label) {
    const { program } = spec;
    if (!this._declarations.has(program)) {
      this._declarations.set(program, declarationsOf(this.modules[program]));
    }
    const code = specializeShader(
      only(this._declarations.get(program), entryPoints),
      { ...spec, city: program !== "lensstate" });
    return this.device.createShaderModule({ label, code });
  }

  /** What fills the city's block table (blocktable.js), or a promise of it. */
  table() {
    if (!this._table) {
      const module = this._module({ ...PLAIN, program: "city" }, TABLE_ENTRIES,
                                  "soar-city-table");
      this._table = tablePrograms(this.device, module).catch(async (err) => {
        this._table = null;              // the next field's renderer asks afresh
        throw await failureOf("The city's table", module, err);
      });
    }
    return this._table;
  }

  /**
   * All that a picture of the night city takes for fields of `form`
   * (lightbake.js fieldForm), each itself or a promise of it: its passes' in
   * the order they are drawn (PassGraph.draws), then the march through the
   * clouds, then the picture over them, `toneMap` or linear radiance (the
   * exposure meter's), with the motion guide beside it where `guide`. Whether
   * its passes light for a tone-mapped picture they read from the block
   * (u.tone_mapped), so one set of those serves both.
   */
  cityPipelines(form, { toneMap = true, guide = false } = {}) {
    const { graph, cloudsPipelineLayout, picturePipelineLayout } = this.city;
    const spec = { ...PLAIN, ...formSwitches(form), toneMap, motionGuide: guide };
    const over = { ...spec, program: "citymarch" };
    return [
      ...graph.draws.map((draw) => this._cityPass(draw, { ...spec, program: "city" })),
      this.pipeline("fs_clouds", [CLOUD_LAYER_FORMAT], over,
                    { layout: cloudsPipelineLayout }),
      this.pipeline("fs_over_clouds",
                    [toneMap ? SAMPLE_FORMAT : ACCUM_FORMAT, ...(guide ? [GUIDE_FORMAT] : [])],
                    over, { layout: picturePipelineLayout }),
    ];
  }

  _cityPass({ entry, formats, layout, depthStencil }, spec) {
    return this.pipeline(entry, formats, spec, { layout, depthStencil });
  }

  /** The city's steam drawn live over a finished picture (passes.wgsl
   *  fs_steam_live). */
  steamPipeline() {
    return this.pipeline("fs_steam_live", [ACCUM_FORMAT], { ...PLAIN, program: "city" },
                         { layout: this.city.steamPipelineLayout });
  }

  /** The step of the lens's water (lenswater.wgsl), in a field of `form`. */
  lensPipeline(form) {
    return this.pipeline("fs_lens_state", [SURFACE_FORMAT],
                         { ...PLAIN, ...formSwitches(form), program: "lensstate" },
                         { layout: this.lensLayout });
  }

  /** Begin on what the night city draws with whatever the clouds over it are:
   *  its passes but the ones that read the field, and its table's programs;
   *  and once the field's `form` is known, on the rest. */
  warmCity(form = null, pictures = []) {
    const plain = { ...PLAIN, program: "city" };
    const begun = form ? pictures.flatMap((p) => this.cityPipelines(form, p))
      : this.city.graph.draws
        .filter(({ entry }) => switchesRead(entry)?.length === 0)
        .map((draw) => this._cityPass(draw, plain));
    // A failure is said by whoever needs the program (pipeline).
    for (const p of [...begun, this.table()]) Promise.resolve(p).catch(() => {});
  }

  /**
   * A render pipeline of entry point `entryPoint` into `formats`, for the
   * specialization `spec` (specializeShader's argument, and its program), as
   * the pipeline itself once it is built, or a promise of it while it is
   * compiling (pipelines.js isPending tells which). Every one that can be
   * compiled while flying goes through here, so they share one cache, one key
   * and one failure rule. The key is what the entry point reads of `spec`
   * (specFor): two specializations it cannot tell apart are one program.
   *
   * Compiled with createRenderPipelineAsync: the live loop never waits on one
   * (see drawFrame's waitForPipeline).
   *
   * A pipeline that fails to build is kept, per key, and THROWN by every
   * later request for that key — synchronously, so the frame that needs it
   * stops loudly — and never replaced by another pipeline: none would render
   * the same picture. The next field's renderer asks afresh (tryAgain).
   *
   * Every compile is also a chance to meet a driver's compiler bugs: bug 22
   * (docs/soar-bugs.md) is Firefox+NVIDIA segfaulting on compiling a
   * specialization.
   */
  pipeline(entryPoint, formats, spec, { layout, depthStencil }) {
    const own = specFor(entryPoint, spec, PLAIN);
    const key = `${entryPoint}|${formats.join("+")}|${shaderVariantKey(own)}`;
    const ready = this.ready.get(key);
    if (ready) return ready;
    const failed = this.failed.get(key);
    if (failed) throw failed;
    let pending = this.pending.get(key);
    if (!pending) {
      const module = this._module(own, ["vs_main", entryPoint],
                                  `soar(${key})`);
      pending = this.device.createRenderPipelineAsync({
        label: `soar(${key})`,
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
        const failure = await failureOf(`The shader (${key})`, module, err);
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
