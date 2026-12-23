// The majorant grid of the Monte Carlo programs, built on the GPU from the
// field as it is stored: shader/bricks.wgsl's host in the browser, the twin of
// cloudyview/soar/bricks.py. The head of bricks.wgsl says what the grid holds.

"use strict";

import { once } from "./programcache.js";
import { retireAfterSubmittedWork } from "./gpu.js";
import { formSwitches, specializeShader } from "./shader.js";
import { structLayout } from "./structs.js";

const WORKGROUP = 64;
// The most bricks one dispatch covers: 32768 workgroups of 64, under the
// 65535 a dimension may have.
const ROW = 1 << 21;
const REACH_CAP = 32;           // bricks.wgsl's BR_REACH_CAP
// The hop codes past 0 (bricks.wgsl's head; bricks.py HOP_BOXES).
const HOP_CODES = 15;
// The most reads of the field, or of the grid, in one submit: bricks.py's
// SUBMIT_READS says why (a driver resets the device under a job of 2 s).
export const SUBMIT_READS = 1 << 29;

/** How many bricks one submit of a pass covers, the pass reading
 *  `readsPerBrick` values a brick: whole workgroups, at most ROW. */
export function submitBricks(readsPerBrick, submitReads = SUBMIT_READS) {
  const most = Math.floor(Math.floor(submitReads / readsPerBrick) / WORKGROUP)
             * WORKGROUP;
  return Math.max(WORKGROUP, Math.min(ROW, most));
}

/** Bricks per field axis: the field's voxels over the brick's, rounded up
 *  (the last brick of an axis may overhang the box). */
export function brickDims(shape, brickVoxels) {
  return shape.map((n) => Math.ceil(n / brickVoxels));
}

export class BrickBuilder {
  /** bricks.wgsl's pipelines on `device`, for fields of `form` (lightbake.js
   *  fieldForm). `source` is the "bricks" program's text (shader.js
   *  loadPrograms), and `sceneLayout` the scene group's layout (witnessLayouts),
   *  which a field with a nest is read by. */
  static async create(device, source, form, sceneLayout) {
    const b = new BrickBuilder();
    b.device = device;
    b.periodic = form.periodic;
    b.nested = form.nested;
    b.paramsLayout = structLayout(source, "BrParams");
    const module = device.createShaderModule({
      label: "bricks",
      // For either way a field is stored: BrParams says which, build by build.
      code: specializeShader(source, { ...formSwitches(form), fieldBricks: false }),
    });
    const vis = GPUShaderStage.COMPUTE;
    b.fieldLayout = device.createBindGroupLayout({
      label: "bricks-field",
      entries: [{ binding: 1, visibility: vis,
                  texture: { sampleType: "float", viewDimension: "3d" } },
                { binding: 11, visibility: vis,
                  texture: { sampleType: "uint", viewDimension: "3d" } }],
    });
    const empty = device.createBindGroupLayout({ entries: [] });
    b.emptyGroup = device.createBindGroup({ layout: empty, entries: [] });
    const uni = { buffer: { type: "uniform" } };
    const rw = { buffer: { type: "storage" } };
    const layout = (...bindings) => device.createBindGroupLayout({
      entries: bindings.map(([binding, kind]) =>
        ({ binding, visibility: vis, ...kind })),
    });
    b.layouts = {
      br_brick_max: layout([0, uni], [1, rw], [3, rw]),
      br_reach: layout([0, uni], [2, rw], [3, rw]),
      br_reach_finish: layout([0, uni], [1, rw], [2, rw]),
      br_hop_first: layout([0, uni], [1, rw], [3, rw], [5, rw]),
      br_hop_wide: layout([0, uni], [2, rw], [3, rw], [5, rw]),
      br_hop_tall: layout([0, uni], [2, rw], [3, rw], [5, rw]),
      br_hop_out: layout([0, uni], [5, rw], [4, { storageTexture: {
        access: "write-only", format: "r32uint", viewDimension: "3d" } }]),
    };
    if (b.nested) b.layouts.br_nest_max = b.layouts.br_brick_max;
    const group0 = (name) => (name === "br_nest_max" ? sceneLayout
      : name.startsWith("br_hop_") ? empty : b.fieldLayout);
    b.pipelines = {};
    await Promise.all(Object.entries(b.layouts).map(async ([name, lay]) => {
      b.pipelines[name] = await device.createComputePipelineAsync({
        label: name,
        layout: device.createPipelineLayout({
          bindGroupLayouts: [group0(name), empty, lay] }),
        compute: { module, entryPoint: name },
      });
    }));
    return b;
  }

  /**
   * The grid of the field in `store` (a fieldbricks.js FieldStore: every
   * voxel in one texture, or the field's own bricks, which are not this
   * grid's), in a storage buffer of float32 per brick: `majorantBuf` if
   * given, else a new one (STORAGE, COPY_SRC, COPY_DST). Of a field with a nest
   * the majorants are of both, read by `scene`, the FieldOnDevice, whose
   * uniforms must have been written. Submitted, not
   * waited for: the queue orders what reads it after. Each pass goes in
   * submits of at most `submitReads` reads (SUBMIT_READS); the grid is the
   * same however it is cut.
   */
  build(store, brickVoxels, majorantBuf = null,
        { submitReads = SUBMIT_READS, scene = null } = {}) {
    const d = this.device;
    const c = brickVoxels;
    if (!(Number.isInteger(c) && c >= 1)) {
      throw new Error(`a brick is a whole number of voxels, 1 or more; got ${c}`);
    }
    if (this.nested && scene === null) {
      throw new Error("the majorants of a field with a nest need its scene");
    }
    const { shape } = store;
    const [nx, ny, nz] = shape;
    if (this.periodic && (nx % c || ny % c)) {
      throw new Error(`a tiled field's bricks must tile its sides: ${nx} x ` +
                      `${ny} voxels are not whole bricks of ${c}`);
    }
    const dims = brickDims(shape, c);
    const count = dims[0] * dims[1] * dims[2];
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC |
                  GPUBufferUsage.COPY_DST;
    if (majorantBuf === null) {
      majorantBuf = d.createBuffer({ label: "majorants", size: count * 4, usage });
    } else if (majorantBuf.size < count * 4) {
      throw new Error("the majorant buffer is smaller than the grid");
    }
    const dist = [0, 1].map(() =>
      d.createBuffer({ label: "brick-distances", size: count * 4, usage }));
    // One block, written again before each submit (its axis and its first
    // brick): the queue keeps a write and a submit in order.
    const params = d.createBuffer({
      size: this.paramsLayout.nbytes,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const block = this.paramsLayout.pack({
      brick_dims: dims, bricks: count, brick_voxels: c,
      field_bricks: store.bricks ? 1 : 0, field_dims: shape });
    const fieldGroup = d.createBindGroup({
      layout: this.fieldLayout,
      entries: [{ binding: 1, resource: store.view },
                { binding: 11, resource: store.indexView }] });
    const group = (name, resources) => this._group(name, resources);
    const perBrick = this._passes(params, block, count, submitReads, fieldGroup);
    // What a thread reads: a brick's voxels and one beyond each face; as much of
    // the nest; the bricks along an axis out to the cap and one more, both ways;
    // its own distance.
    const first = { 0: params, 1: majorantBuf, 3: dist[0] };
    perBrick("br_brick_max", group("br_brick_max", first), (c + 2) ** 3);
    if (this.nested) {
      perBrick("br_nest_max", group("br_nest_max", first),
               scene.voxel.reduce((n, v, k) =>
                 n * (Math.ceil(c * v / scene.nestVoxel[k]) + 2), 1),
               { group0: scene.sceneGroup() });
    }
    let [src, dst] = dist;
    for (let axis = 0; axis < 3; axis++) {
      perBrick("br_reach", group("br_reach", { 0: params, 2: src, 3: dst }),
               2 * (REACH_CAP + 1) + 1, { axis });
      [src, dst] = [dst, src];
    }
    perBrick("br_reach_finish",
             group("br_reach_finish", { 0: params, 1: majorantBuf, 2: src }), 1);
    retireAfterSubmittedWork(d, ...dist, params);
    return majorantBuf;
  }

  /** The bind group of pass `name`: buffers whole, and texture views. */
  _group(name, resources) {
    return this.device.createBindGroup({
      layout: this.layouts[name],
      entries: Object.entries(resources).map(([binding, r]) =>
        ({ binding: Number(binding),
           resource: r instanceof GPUBuffer ? { buffer: r } : r })),
    });
  }

  /** perBrick(name, group, reads, words): a pass over the `count` bricks,
   *  `reads` values each, in submits of at most `submitReads`, with `words`
   *  of BrParams set. */
  _passes(params, block, count, submitReads, fieldGroup = this.emptyGroup) {
    const d = this.device;
    return (name, grp, reads, { axis = 0, code = 0, group0 = fieldGroup } = {}) => {
      const per = submitBricks(reads, submitReads);
      for (let first = 0; first < count; first += per) {
        this.paramsLayout.write(block, { axis, first, code });
        d.queue.writeBuffer(params, 0, block);
        const enc = d.createCommandEncoder({ label: "bricks" });
        const cp = enc.beginComputePass();
        cp.setPipeline(this.pipelines[name]);
        cp.setBindGroup(0, group0);
        cp.setBindGroup(1, this.emptyGroup);
        cp.setBindGroup(2, grp);
        cp.dispatchWorkgroups(
          Math.ceil(Math.min(per, count - first) / WORKGROUP), 1, 1);
        cp.end();
        d.queue.submit([enc.finish()]);
      }
    };
  }

  /** The texture of how far a ray may hop from each brick by the octant it
   *  goes in (bricks.wgsl's head), from the majorants of `build` over `dims`
   *  bricks: r32uint, (z, y, x). Submitted, not waited for. */
  hops(majorantBuf, dims, { submitReads = SUBMIT_READS } = {}) {
    const d = this.device;
    const count = dims[0] * dims[1] * dims[2];
    const [codes, ...held] = [0, 1, 2].map(() => d.createBuffer({
      label: "brick-hops", size: count * 4, usage: GPUBufferUsage.STORAGE }));
    const tex = d.createTexture({
      label: "brick-hops", size: [dims[2], dims[1], dims[0]], dimension: "3d",
      format: "r32uint",
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING |
             GPUTextureUsage.COPY_SRC });
    const params = d.createBuffer({
      size: this.paramsLayout.nbytes,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const block = this.paramsLayout.pack({ brick_dims: dims, bricks: count });
    const perBrick = this._passes(params, block, count, submitReads);
    let [src, dst] = held;
    perBrick("br_hop_first", this._group("br_hop_first", {
      0: params, 1: majorantBuf, 3: src, 5: codes }), 1);
    // The boxes 1 high, then each height's from the last's.
    for (let code = 2; code <= HOP_CODES; code++) {
      if (code > 3 && code % 3 === 2) continue;   // made with the one before it
      const [name, reads] = code > 3 && code % 3 === 1
        ? ["br_hop_tall", 6] : ["br_hop_wide", 9];
      perBrick(name, this._group(name, {
        0: params, 2: src, 3: dst, 5: codes }), reads, { code });
      [src, dst] = [dst, src];
    }
    perBrick("br_hop_out", this._group("br_hop_out", {
      0: params, 5: codes, 4: tex.createView() }), 1);
    retireAfterSubmittedWork(d, ...held, codes, params);
    return tex;
  }
}

/** BrickBuilder.create's builder, kept for the device (programcache.js): it
 *  holds programs and nothing of a field. */
export function brickBuilder(device, source, form, sceneLayout) {
  // How the field is stored is told build by build, and its levels are read
  // only for a nest's place among them.
  const key = `${form.periodic}|${form.nested ? `nested|${form.uneven}` : ""}`;
  return once(device, `bricks|${key}`,
              () => BrickBuilder.create(device, source, form, sceneLayout));
}
