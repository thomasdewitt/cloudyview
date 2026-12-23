// Water on the camera's lens after it flies through cloud: the drops and what
// they do (shader/lens/water.wgsl), and the picture seen through them
// (shader/lens/view.wgsl), stepped and drawn on the card a frame at a time.
// cloudyview/soar/lens.py does the same for a flight rendered from Python.

"use strict";

import { structLayout } from "../structs.js";
import { SURFACE_FORMAT } from "./formats.js";

const SMALL_FORMAT = "rgba16float";
const STEPS_PER_SECOND = 60;            // LENS_STEP
const DROP_BYTES = 32;                  // struct Drop
// How bright the sun is in a drop, in display values, and the night city's moon.
const GLINT = 2.0;
const GLINT_NIGHT = 0.15;
// The module's bindings.
const BINDING = { lens: 0, air: 1, head: 2, drops: 3, after: 4, meets: 5, small: 6,
                  samp: 7 };

/** Whole steps of the water in the frames' time (lens.py LensClock). */
export class LensClock {
  constructor() {
    this.left = 0.0;                    // of a step
  }

  /** How many steps to take `dt` seconds on; `left` is what is over. */
  advance(dt) {
    if (!(Number.isFinite(dt) && dt >= 0)) {
      throw new Error(`the lens's dt must be finite and 0 or more; got ${dt}.`);
    }
    const due = this.left + dt * STEPS_PER_SECOND;
    // A frame of two steps to within rounding is two steps.
    const steps = Math.floor(due + 1e-6);
    this.left = Math.max(due - steps, 0.0);
    return steps;
  }

  get since() { return this.left / STEPS_PER_SECOND; }
}

/** struct LensFrame's values, for the view of the packed block `u`
 *  (uniforms.js), drawn `height` pixels tall. */
export function lensFrame(u, height, since, glint) {
  const [forward, right, up, sun] = [1, 2, 3, 4].map((k) => u.subarray(4 * k, 4 * k + 3));
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const [tanHalfFov, aspect] = [u[3], u[7]];
  return { aspect, focal: 0.5 * aspect / tanHalfFov, down: up[2], pixel: 1.0 / height,
           sun: [dot(right, sun), -dot(up, sun), dot(forward, sun)], glint, since };
}

/** The value of `const name` in the lens's source. */
const constant = (source, name) =>
  source.match(new RegExp(`^const ${name}: [^=]+ = ([^;]+);`, "m"))[1];

export class LensWater {
  /** A dry lens over the sea, or the city at `night`, on `source`, the lens's
   *  module (shader.js loadShaders). */
  constructor(device, source, { night }) {
    this.device = device;
    this.glint = night ? GLINT_NIGHT : GLINT;
    this.clock = new LensClock();
    this.count = parseInt(constant(source, "LENS_DROPS"), 10);
    this.frame = structLayout(source, "LensFrame");
    const { COMPUTE, FRAGMENT, VERTEX } = GPUShaderStage;
    const layout = (label, visibility, kinds) => device.createBindGroupLayout({
      label, entries: Object.entries(kinds).map(([name, kind]) => (
        { binding: BINDING[name], visibility, ...kind })) });
    const uniform = { buffer: {} };
    const reads = { buffer: { type: "read-only-storage" } };
    const writes = { buffer: { type: "storage" } };
    const exact = { texture: { sampleType: "unfilterable-float" } };
    const smooth = { texture: { sampleType: "float" } };
    const sampler = { sampler: { type: "filtering" } };
    this._stepLayout = layout("lens-step", COMPUTE, {
      lens: uniform, air: exact, head: writes, drops: reads, after: writes, meets: writes });
    this._smallLayout = layout("lens-small", FRAGMENT, { small: exact });
    this._smallerLayout = layout("lens-smaller", FRAGMENT, { small: smooth, samp: sampler });
    this._dropLayout = layout("lens-drops", VERTEX | FRAGMENT, {
      lens: uniform, air: exact, drops: reads, small: smooth, samp: sampler });

    this.module = device.createShaderModule({ label: "lens", code: source });
    const pipelineLayout = (l) => device.createPipelineLayout({ bindGroupLayouts: [l] });
    this._steps = ["cs_begin", "cs_meet", "cs_move"].map((entryPoint) =>
      device.createComputePipeline({
        label: entryPoint, layout: pipelineLayout(this._stepLayout),
        compute: { module: this.module, entryPoint } }));
    const full = (entryPoint, l) => device.createRenderPipeline({
      label: entryPoint, layout: pipelineLayout(l),
      vertex: { module: this.module, entryPoint: "vs_full" },
      fragment: { module: this.module, entryPoint, targets: [{ format: SMALL_FORMAT }] },
      primitive: { topology: "triangle-list" } });
    this._small = full("fs_small", this._smallLayout);
    this._smaller = full("fs_smaller", this._smallerLayout);
    this._dropPipelines = new Map();    // by target format

    const texture = (size, format, mipLevelCount = 1) => device.createTexture({
      label: "lens", size, format, mipLevelCount,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    this.air = texture([1, 1], SURFACE_FORMAT);
    const levels = Math.round(Number(constant(source, "LENS_SMALL_LAST"))) + 1;
    const size = constant(source, "LENS_SMALL").split("(")[1].match(/[\d.]+/g).map(Number);
    this.smallPicture = texture(size, SMALL_FORMAT, levels);
    this._levels = Array.from({ length: levels }, (_, baseMipLevel) =>
      this.smallPicture.createView({ baseMipLevel, mipLevelCount: 1 }));
    this._sampler = device.createSampler({
      magFilter: "linear", minFilter: "linear", mipmapFilter: "linear" });
    this._frameBuf = device.createBuffer({
      label: "lens-frame", size: this.frame.nbytes,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const storage = (bytes) => device.createBuffer({
      label: "lens", size: bytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    this._head = storage(16 + 2 * 4 * (this.count / 32));       // struct LensHead
    this._meets = storage(4 * this.count);
    // The drops, and the drops a step later: two, in turn.
    this._drops = [storage(DROP_BYTES * this.count), storage(DROP_BYTES * this.count)];
    this._now = 0;
    // Group k reads drops k and writes the other.
    const group = (l, resources) => this._group(l, resources);
    const air = this.air.createView();
    this._stepGroups = [0, 1].map((k) => group(this._stepLayout, {
      lens: this._frameBuf, air, head: this._head, drops: this._drops[k],
      after: this._drops[1 - k], meets: this._meets }));
    this._dropGroups = [0, 1].map((k) => group(this._dropLayout, {
      lens: this._frameBuf, air, drops: this._drops[k],
      small: this.smallPicture.createView(), samp: this._sampler }));
    this._smallerGroups = this._levels.slice(0, -1).map((above) =>
      group(this._smallerLayout, { small: above, samp: this._sampler }));

    // The head, read back a frame or so late and never waited on: whether
    // there is water on the lens or about to be.
    this._readBuf = device.createBuffer({
      label: "lens-read", size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    this._reading = "no";               // "no", "copied" or "mapping"
    // Counted up when the lens is dried, so that a read of before is not taken.
    this._dried = 0;
    /** No drop on the lens and none landing, as of the last read. */
    this.dry = true;
  }

  _group(layout, resources) {
    return this.device.createBindGroup({ layout, entries: Object.entries(resources).map(
      ([name, r]) => ({ binding: BINDING[name],
                        resource: r instanceof GPUBuffer ? { buffer: r } : r })) });
  }

  _pass(encoder, view, pipeline, group) {
    const p = encoder.beginRenderPass({ colorAttachments: [{
      view, loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 0 } }] });
    p.setPipeline(pipeline);
    p.setBindGroup(0, group);
    p.draw(3);
    p.end();
  }

  /**
   * The water `dt` seconds on. `airPipeline` (Programs.lensAirPipeline) reads
   * the field and the camera in `sceneGroup`; `u` is the packed block that is
   * in it, and `height` the output's in pixels.
   */
  encodeStep(encoder, { dt, airPipeline, sceneGroup, u, height }) {
    this._pass(encoder, this.air.createView(), airPipeline, sceneGroup);
    const steps = this.clock.advance(dt);
    this.device.queue.writeBuffer(this._frameBuf, 0, this.frame.pack(
      lensFrame(u, height, this.clock.since, this.glint)));
    if (steps > 0) {
      const p = encoder.beginComputePass({ label: "lens" });
      for (let k = 0; k < steps; k++) {
        p.setBindGroup(0, this._stepGroups[this._now]);
        this._steps.forEach((pipeline, i) => {
          p.setPipeline(pipeline);
          p.dispatchWorkgroups(i === 0 ? 1 : this.count / 64);
        });
        this._now = 1 - this._now;
      }
      p.end();
    }
    if (this._reading === "no") {
      encoder.copyBufferToBuffer(this._head, 0, this._readBuf, 0, 16);
      this._reading = "copied";
    }
  }

  /** The drops over what `targetView` holds, which is `picture`, a texture of
   *  display values, and whatever flies in front of it. */
  encodeDrops(encoder, picture, targetView, targetFormat) {
    this._pass(encoder, this._levels[0], this._small,
               this._group(this._smallLayout, { small: picture.createView() }));
    this._smallerGroups.forEach((group, k) =>
      this._pass(encoder, this._levels[k + 1], this._smaller, group));
    const p = encoder.beginRenderPass({ label: "lens", colorAttachments: [{
      view: targetView, loadOp: "load", storeOp: "store" }] });
    p.setPipeline(this._dropPipeline(targetFormat));
    p.setBindGroup(0, this._dropGroups[this._now]);
    p.draw(4, this.count);
    p.end();
  }

  _dropPipeline(format) {
    let pipeline = this._dropPipelines.get(format);
    if (!pipeline) {
      const over = { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" };
      pipeline = this.device.createRenderPipeline({
        label: `lens-drops(${format})`,
        layout: this.device.createPipelineLayout({ bindGroupLayouts: [this._dropLayout] }),
        vertex: { module: this.module, entryPoint: "vs_drop" },
        fragment: { module: this.module, entryPoint: "fs_drop",
                    targets: [{ format, blend: { color: over, alpha: over } }] },
        primitive: { topology: "triangle-strip" } });
      this._dropPipelines.set(format, pipeline);
    }
    return pipeline;
  }

  /** Read the copy of the last step's head: called right after the submit
   *  that carries it. */
  startRead() {
    if (this._reading !== "copied") return;
    this._reading = "mapping";
    const dried = this._dried;
    this._readBuf.mapAsync(GPUMapMode.READ).then(() => {
      const words = this._readBuf.getMappedRange();
      const alive = new Uint32Array(words)[1];
      const cloud = new Float32Array(words)[3];
      this._readBuf.unmap();
      if (dried === this._dried) this.dry = alive === 0 && cloud === 0;
      this._reading = "no";
    }, () => {
      this._reading = "no";
    });
  }

  /** A dry lens: the start of a video, or the toggle switched off. */
  reset() {
    const encoder = this.device.createCommandEncoder();
    for (const buffer of [this._head, ...this._drops]) encoder.clearBuffer(buffer);
    this.device.queue.submit([encoder.finish()]);
    this.clock = new LensClock();
    this._dried += 1;
    this.dry = true;
  }

  /** The switch turned on: until it is read, it may be about to wet. */
  begin() {
    this._dried += 1;
    this.dry = false;
  }

  destroy() {
    for (const r of [this.air, this.smallPicture, this._frameBuf, this._head, this._meets,
                     ...this._drops, this._readBuf]) {
      r.destroy();
    }
  }
}
