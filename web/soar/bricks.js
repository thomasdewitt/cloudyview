// The majorant grid of the Monte Carlo programs, built on the GPU from the
// field as it is stored: shader/bricks.wgsl's host in the browser, the twin of
// cloudyview/soar/bricks.py. The head of bricks.wgsl says what the grid holds.

"use strict";

import { retireAfterSubmittedWork } from "./gpu.js";
import { specializeShader } from "./shader.js";

export const BRICKS_FILE = "bricks.wgsl";
const PARAMS_NBYTES = 48;
const WORKGROUP = 64;
const ROW = 1 << 21;            // bricks.wgsl's BR_ROW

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
   * waited for: the queue orders what reads it after.
   */
  build(store, brickVoxels, majorantBuf = null) {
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
    const params = [0, 1, 2].map((axis) => {
      const buf = d.createBuffer({
        size: PARAMS_NBYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      d.queue.writeBuffer(buf, 0, new Uint32Array(
        [dims[0], dims[1], dims[2], count,
         c, axis, store.bricks ? 1 : 0, 0, nx, ny, nz, 0]));
      return buf;
    });
    const fieldGroup = d.createBindGroup({
      layout: this.fieldLayout,
      entries: [{ binding: 1, resource: store.view },
                { binding: 11, resource: store.indexView }] });
    const group = (name, resources) => d.createBindGroup({
      layout: this.layouts[name],
      entries: Object.entries(resources).map(([binding, buffer]) =>
        ({ binding: Number(binding), resource: { buffer } })),
    });
    const enc = d.createCommandEncoder({ label: "bricks" });
    const perBrick = (name, grp) => {
      const cp = enc.beginComputePass();
      cp.setPipeline(this.pipelines[name]);
      cp.setBindGroup(0, fieldGroup);
      cp.setBindGroup(1, this.emptyGroup);
      cp.setBindGroup(2, grp);
      cp.dispatchWorkgroups(Math.ceil(Math.min(count, ROW) / WORKGROUP),
                            Math.ceil(count / ROW), 1);
      cp.end();
    };
    perBrick("br_brick_max",
             group("br_brick_max", { 0: params[0], 1: majorantBuf, 3: dist[0] }));
    let [src, dst] = dist;
    for (let axis = 0; axis < 3; axis++) {
      perBrick("br_reach", group("br_reach", { 0: params[axis], 2: src, 3: dst }));
      [src, dst] = [dst, src];
    }
    perBrick("br_reach_finish",
             group("br_reach_finish", { 0: params[0], 1: majorantBuf, 2: src }));
    d.queue.submit([enc.finish()]);
    retireAfterSubmittedWork(d, ...dist, ...params);
    return majorantBuf;
  }
}
