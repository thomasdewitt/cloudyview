// A trial (benchmarking/2026-12-23-mac): the extinction averaged over 2 or 4
// voxels a side, with coarser copies of that under it, which witness's march
// reads far off in place of single points of the field
// (shader/lightmarch/field.wgsl lm_sigma_from).

"use strict";

import { once } from "./programcache.js";
import { retireAfterSubmittedWork } from "./gpu.js";

/** How many copies there are, each half as fine as the one before. */
export const FAR_COPIES = 3;
/** The most the first may take (bytes): over it, it is of 4 voxels a side. */
const MOST_BYTES = 96 * 2 ** 20;
/** The most reads of the field in one submit. */
const SUBMIT_READS = 2 ** 27;

// The field lies in its texture as (z, y, x), and so does the copy: a pass
// draws one plane of field x. A texel past the field's top holds clear air.
const SOURCE = `
struct Far { dims: vec3<i32>, bricks: u32, per: i32 };
@group(0) @binding(0) var<uniform> far: Far;
@group(0) @binding(1) var vol: texture_3d<f32>;
@group(0) @binding(2) var bricks: texture_3d<u32>;
struct Out { @builtin(position) at: vec4<f32>, @location(0) @interpolate(flat) plane: u32 };

@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) plane: u32) -> Out {
  let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
  return Out(vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0), plane);
}

@fragment fn field(in: Out) -> @location(0) vec4<f32> {
  let first = vec3<i32>(i32(in.plane), i32(in.at.y), i32(in.at.x)) * far.per;
  if (first.z >= far.dims.z) { return vec4<f32>(0.0); }
  var from_voxel = vec3<i32>(0);
  if (far.bricks == 1u) {
    // The texel's voxels are all in one brick (fieldbricks.wgsl: 16 a side,
    // stored 17).
    let b = first / 16;
    let e = textureLoad(bricks, b.zyx, 0).r;
    if (e == 0xFFFFFFFFu) { return vec4<f32>(0.0); }
    let slot = vec3<i32>(vec3<u32>(e, e >> 10u, e >> 20u) & vec3<u32>(1023u));
    from_voxel = slot * 17 - b * 16;
  }
  var sum = 0.0;
  for (var x = 0; x < far.per; x++) {
    for (var y = 0; y < far.per; y++) {
      for (var z = 0; z < far.per; z++) {
        let v = first + vec3<i32>(x, y, z);
        if (v.z < far.dims.z) { sum += textureLoad(vol, (v + from_voxel).zyx, 0).r; }
      }
    }
  }
  return vec4<f32>(sum / f32(far.per * far.per * far.per));
}

@fragment fn half(in: Out) -> @location(0) vec4<f32> {
  let first = vec3<i32>(vec2<i32>(in.at.xy), i32(in.plane)) * 2;
  var sum = 0.0;
  for (var i = 0; i < 8; i++) {
    sum += textureLoad(vol, first + (vec3<i32>(i, i >> 1u, i >> 2u) & vec3<i32>(1)), 0).r;
  }
  return vec4<f32>(sum / 8.0);
}`;

function programs(device) {
  return once(device, "farcopy", async () => {
    const module = device.createShaderModule({ label: "farcopy", code: SOURCE });
    const visibility = GPUShaderStage.FRAGMENT;
    const layout = device.createBindGroupLayout({ label: "farcopy", entries: [
      { binding: 0, visibility, buffer: { type: "uniform" } },
      { binding: 1, visibility, texture: { sampleType: "float", viewDimension: "3d" } },
      { binding: 2, visibility, texture: { sampleType: "uint", viewDimension: "3d" } }] });
    const make = (entryPoint) => device.createRenderPipelineAsync({
      label: `farcopy ${entryPoint}`,
      layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
      vertex: { module, entryPoint: "vs" },
      fragment: { module, entryPoint, targets: [{ format: "r16float" }] },
      primitive: { topology: "triangle-list" } });
    const [field, half] = await Promise.all([make("field"), make("half")]);
    return { layout, field, half };
  });
}

/**
 * The copy of the field in `store` (fieldstore.js): { tex, per, levels }, `per`
 * the voxels along a side of its first copy's texels and `levels` how many of
 * the field's the texture is high, with the clear ones that make it whole. Null
 * for a field whose sides are not whole texels of the coarsest copy. Submitted,
 * not waited for.
 */
export async function farCopy(device, store) {
  const [nx, ny, nz] = store.shape;
  const whole = 2 ** (FAR_COPIES - 1);
  const sizeAt = (per) => [Math.ceil(nz / (per * whole)) * whole, ny / per, nx / per];
  const bytes = ([a, b, c]) => a * b * c * 2;
  const per = bytes(sizeAt(2)) <= MOST_BYTES ? 2 : 4;
  if (nx % (per * whole) || ny % (per * whole)) return null;
  const size = sizeAt(per);
  const { layout, field, half } = await programs(device);
  const tex = device.createTexture({
    label: "far-copy", size, dimension: "3d", format: "r16float", mipLevelCount: FAR_COPIES,
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING |
           GPUTextureUsage.COPY_SRC });
  const params = device.createBuffer({
    label: "farcopy", size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(params, 0, new Int32Array([nx, ny, nz, store.bricks ? 1 : 0, per]));
  for (let m = 0; m < FAR_COPIES; m++) {
    const from = m === 0 ? store.view
      : tex.createView({ baseMipLevel: m - 1, mipLevelCount: 1 });
    const group = device.createBindGroup({ layout, entries: [
      { binding: 0, resource: { buffer: params } }, { binding: 1, resource: from },
      { binding: 2, resource: store.indexView }] });
    const view = tex.createView({ baseMipLevel: m, mipLevelCount: 1 });
    const planes = size[2] >> m;
    const reads = (size[0] >> m) * (size[1] >> m) * (m === 0 ? per ** 3 : 8);
    const some = Math.max(1, Math.floor(SUBMIT_READS / reads));
    for (let first = 0; first < planes; first += some) {
      const enc = device.createCommandEncoder({ label: "farcopy" });
      for (let x = first; x < Math.min(planes, first + some); x++) {
        const pass = enc.beginRenderPass({ colorAttachments: [{
          view, depthSlice: x, loadOp: "clear", storeOp: "store" }] });
        pass.setPipeline(m === 0 ? field : half);
        pass.setBindGroup(0, group);
        pass.draw(3, 1, 0, x);
        pass.end();
      }
      device.queue.submit([enc.finish()]);
    }
  }
  retireAfterSubmittedWork(device, params);
  return { tex, per, levels: size[0] * per };
}
