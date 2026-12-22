// The night city's block table, on the GPU.
//
// What stands on each of the tile's blocks, and a pyramid of how high it
// stands: city/blocks.wgsl says what they hold and how the passes read them.
// They are a function of the tile alone, filled once by the shader's own
// entry points. cloudyview/soar/blocktable.py is the Python host's twin.

"use strict";

import { guardAllocation } from "./gpu.js";
import { UNIFORM_NBYTES } from "./constants.js";
import { SLOT } from "./uniforms.js";

const BLOCK_BYTES = 64;
const TABLE_WORKGROUP = 8;

/** How many values the pyramid over n by n blocks holds, down to one. */
export const pyramidValues = (n) => (4 * n * n - 1) / 3;

export class BlockTable {
  /** The table of an n by n tile. `layout` and `group` are group 2 of the
   *  passes that read it, `group` once fill() has resolved. */
  constructor(device, n) {
    if (n < 1 || (n & (n - 1)) !== 0) {
      throw new Error(`the city's tile must be a power of two blocks a side, `
                      + `for the pyramid over it; this one is ${n}.`);
    }
    this.device = device;
    this.n = n;
    this.buffers = [];
    this.layout = this._layout(GPUShaderStage.FRAGMENT,
                               { 0: "read-only-storage",
                                 1: "read-only-storage" });
    this.group = null;
  }

  _layout(visibility, types) {
    return this.device.createBindGroupLayout({
      label: "soar-city-table",
      entries: Object.entries(types).map(([binding, type]) => ({
        binding: Number(binding), visibility, buffer: { type } })),
    });
  }

  _group(layout, bindings) {
    return this.device.createBindGroup({
      label: "soar-city-table", layout,
      entries: bindings.map((binding, k) => ({
        binding, resource: { buffer: this.buffers[k] } })),
    });
  }

  /** Work the table out from the tile, whose blocks are `cellM` metres:
   *  `module` is the city's. Resolves once it is submitted. */
  async fill(module, tileView, cellM) {
    const d = this.device;
    const n = this.n;
    const sizes = [n * n * BLOCK_BYTES, 4 * pyramidValues(n)];
    this.buffers = await guardAllocation(
      d, "the city's block table", sizes[0] + sizes[1],
      () => sizes.map((size, k) => d.createBuffer({
        label: ["soar-city-table", "soar-city-tops"][k],
        size, usage: GPUBufferUsage.STORAGE })));
    // Of the scene's uniforms the table reads the size of a block.
    const uniforms = d.createBuffer({
      label: "soar-city-table-uniforms", size: UNIFORM_NBYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    d.queue.writeBuffer(uniforms, 4 * SLOT.TILE_CELL,
                        new Float32Array([cellM]));
    const COMPUTE = GPUShaderStage.COMPUTE;
    const sceneLayout = d.createBindGroupLayout({
      label: "soar-city-table-scene",
      entries: [
        { binding: 0, visibility: COMPUTE, buffer: { type: "uniform" } },
        { binding: 3, visibility: COMPUTE,
          texture: { sampleType: "float", viewDimension: "2d" } }],
    });
    const none = d.createBindGroupLayout({ entries: [] });
    const out = this._layout(COMPUTE, { 2: "storage", 3: "storage" });
    const layout = d.createPipelineLayout({
      bindGroupLayouts: [sceneLayout, none, out] });
    const [table, tops] = await Promise.all(
      ["cs_city_table", "cs_city_tops"].map((entryPoint) =>
        d.createComputePipelineAsync({
          label: `soar-${entryPoint}`, layout,
          compute: { module, entryPoint } })));
    const encoder = d.createCommandEncoder();
    const pass = encoder.beginComputePass({ label: "soar-city-table" });
    pass.setBindGroup(0, d.createBindGroup({
      layout: sceneLayout, entries: [
        { binding: 0, resource: { buffer: uniforms } },
        { binding: 3, resource: tileView }] }));
    pass.setBindGroup(1, d.createBindGroup({ layout: none, entries: [] }));
    pass.setBindGroup(2, this._group(out, [2, 3]));
    pass.setPipeline(table);
    const across = Math.ceil(n / TABLE_WORKGROUP);
    pass.dispatchWorkgroups(across, across);
    pass.setPipeline(tops);
    for (let m = n / 2; m >= 1; m /= 2) pass.dispatchWorkgroups(m, m);
    pass.end();
    d.queue.submit([encoder.finish()]);
    uniforms.destroy();
    this.group = this._group(this.layout, [0, 1]);
  }

  destroy() {
    for (const b of this.buffers) b.destroy();
  }
}
