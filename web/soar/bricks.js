// The majorant grid of the Monte Carlo programs, built on the GPU from the
// field as it is stored: shader/bricks.wgsl's host in the browser, the twin of
// cloudyview/soar/bricks.py. The head of bricks.wgsl says what the grid holds.

"use strict";

import { retireAfterSubmittedWork } from "./gpu.js";
import { specializeShader } from "./shader.js";

export const BRICKS_FILE = "bricks.wgsl";
const PARAMS_NBYTES = 48;
const WORKGROUP = 64;
// The most bricks one dispatch covers: 32768 workgroups of 64, under the
// 65535 a dimension may have.
const ROW = 1 << 21;
const REACH_CAP = 32;           // bricks.wgsl's BR_REACH_CAP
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

/** The program's module, without the switch header: the ocean's module
 *  (whose `vol` is the field), then bricks.wgsl, as bricks.assemble(). */
export function assembleBricks(oceanModule, bricksText) {
  return [oceanModule, bricksText].join("\n");
}

export class BrickBuilder {
  /** bricks.wgsl's pipelines on `device`, for a tiled field or not.
   *  `source` is assembleBricks' text. */
  static async create(device, source, { periodic }) {
    const b = new BrickBuilder();
    b.device = device;
    b.periodic = Boolean(periodic);
    const module = device.createShaderModule({
      label: "bricks",
      code: specializeShader(source, { periodic: b.periodic, nested: false,
                                       lightCache: false,
                                       // For either form of field: BrParams
                                       // says which, build by build.
                                       fieldBricks: false }),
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
    };
    b.pipelines = {};
    await Promise.all(Object.entries(b.layouts).map(async ([name, lay]) => {
      b.pipelines[name] = await device.createComputePipelineAsync({
        label: name,
        layout: device.createPipelineLayout({
          bindGroupLayouts: [b.fieldLayout, empty, lay] }),
        compute: { module, entryPoint: name },
      });
    }));
    return b;
  }

  /**
   * The grid of the field in `store` (a fieldbricks.js FieldStore: every
   * voxel in one texture, or the field's own bricks, which are not this
   * grid's), in a storage buffer of float32 per brick: `majorantBuf` if
   * given, else a new one (STORAGE, COPY_SRC, COPY_DST). Submitted, not
   * waited for: the queue orders what reads it after. Each pass goes in
   * submits of at most `submitReads` reads (SUBMIT_READS); the grid is the
   * same however it is cut.
   */
  build(store, brickVoxels, majorantBuf = null,
        { submitReads = SUBMIT_READS } = {}) {
    const d = this.device;
    const c = brickVoxels;
    if (!(Number.isInteger(c) && c >= 1)) {
      throw new Error(`a brick is a whole number of voxels, 1 or more; got ${c}`);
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
      size: PARAMS_NBYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const words = new Uint32Array(
      [dims[0], dims[1], dims[2], count,
       c, 0, store.bricks ? 1 : 0, 0, nx, ny, nz, 0]);
    const fieldGroup = d.createBindGroup({
      layout: this.fieldLayout,
      entries: [{ binding: 1, resource: store.view },
                { binding: 11, resource: store.indexView }] });
    const group = (name, resources) => d.createBindGroup({
      layout: this.layouts[name],
      entries: Object.entries(resources).map(([binding, buffer]) =>
        ({ binding: Number(binding), resource: { buffer } })),
    });
    const perBrick = (name, grp, reads, axis = 0) => {
      const per = submitBricks(reads, submitReads);
      for (let first = 0; first < count; first += per) {
        words[5] = axis;
        words[7] = first;
        d.queue.writeBuffer(params, 0, words);
        const enc = d.createCommandEncoder({ label: "bricks" });
        const cp = enc.beginComputePass();
        cp.setPipeline(this.pipelines[name]);
        cp.setBindGroup(0, fieldGroup);
        cp.setBindGroup(1, this.emptyGroup);
        cp.setBindGroup(2, grp);
        cp.dispatchWorkgroups(
          Math.ceil(Math.min(per, count - first) / WORKGROUP), 1, 1);
        cp.end();
        d.queue.submit([enc.finish()]);
      }
    };
    // What a thread reads: a brick's voxels and one beyond each face; the
    // bricks along an axis out to the cap and one more, both ways; its own
    // distance.
    perBrick("br_brick_max",
             group("br_brick_max", { 0: params, 1: majorantBuf, 3: dist[0] }),
             (c + 2) ** 3);
    let [src, dst] = dist;
    for (let axis = 0; axis < 3; axis++) {
      perBrick("br_reach", group("br_reach", { 0: params, 2: src, 3: dst }),
               2 * (REACH_CAP + 1) + 1, axis);
      [src, dst] = [dst, src];
    }
    perBrick("br_reach_finish",
             group("br_reach_finish", { 0: params, 1: majorantBuf, 2: src }), 1);
    retireAfterSubmittedWork(d, ...dist, params);
    return majorantBuf;
  }
}
