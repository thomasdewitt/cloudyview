// The extinction averaged over 2 or 4 voxels a side, with coarser copies of that
// under it: what glimpse reads far off, at the tiers that fly it so
// (constants.js tierFlown), in place of single points of the field
// (shader/lightmarch/field.wgsl lm_sigma_from). Where far cloud ends is then
// no longer the field's to the voxel, which is allowed there and nowhere else:
// benchmarking/2026-12-23-mac/results.md.

"use strict";

import { once } from "./programcache.js";
import { closeAllocations, openAllocations, retireAfterSubmittedWork } from "./gpu.js";
import { sharedJobS, tauSlabPlanes } from "./lightmarch.js";

/** The most copies there are, each half as fine as the one before. */
const MOST_COPIES = 3;
/** The most the first may take (bytes): over it, it is of 4 voxels a side. */
const MOST_BYTES = 96 * 2 ** 20;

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
 * What the copies of a field of `shape` voxels, (nx, ny, nz), are: { per, size,
 * copies }, `per` the voxels along a side of the first one's texels, `size` its
 * texture's and `copies` how many there are. Null where the field's sides are
 * not whole texels of the first, as a field that repeats needs.
 */
export function farCopyShape([nx, ny, nz]) {
  const whole = 2 ** (MOST_COPIES - 1);
  const sizeAt = (per) => [Math.ceil(nz / (per * whole)) * whole, ny / per, nx / per];
  const bytes = ([a, b, c]) => a * b * c * 2;
  const per = bytes(sizeAt(2)) <= MOST_BYTES ? 2 : 4;
  let copies = 0;
  while (copies < MOST_COPIES && nx % (per << copies) === 0 && ny % (per << copies) === 0) {
    copies += 1;
  }
  return copies ? { per, size: sizeAt(per), copies } : null;
}

/**
 * The copies of the field in `store` (fieldstore.js), made beside the frames:
 * { tex, per, levels }, `levels` how many of the field's the texture is high,
 * with the clear ones that make it whole. A few planes a job, sized as the
 * other work that shares the card is (lightmarch.js sharedJobS). onJob() after
 * each; what it throws ends the making, and its memory is given back.
 */
export async function farCopy(device, store, { onJob = null } = {}) {
  const shape = farCopyShape(store.shape);
  if (!shape) throw new Error(`a field of ${store.shape.join("x")} voxels has no coarse copy`);
  const { per, size, copies } = shape;
  const { layout, field, half } = await programs(device);
  openAllocations(device);
  const tex = device.createTexture({
    label: "far-copy", size, dimension: "3d", format: "r16float", mipLevelCount: copies,
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING |
           GPUTextureUsage.COPY_SRC });
  await closeAllocations(device, "the coarse copies of the field",
                         size[0] * size[1] * size[2] * 2 * 8 / 7, tex);
  const params = device.createBuffer({
    label: "farcopy", size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(params, 0, new Int32Array(
    [...store.shape, store.bricks ? 1 : 0, per]));
  try {
    const { queue } = device;
    const t0 = performance.now();
    let from = t0;
    for (let m = 0; m < copies; m++) {
      const source = m === 0 ? store.view
        : tex.createView({ baseMipLevel: m - 1, mipLevelCount: 1 });
      const group = device.createBindGroup({ layout, entries: [
        { binding: 0, resource: { buffer: params } }, { binding: 1, resource: source },
        { binding: 2, resource: store.indexView }] });
      const view = tex.createView({ baseMipLevel: m, mipLevelCount: 1 });
      const all = size[2] >> m;
      let n = 1;
      for (let first = 0; first < all;) {
        n = Math.min(n, all - first);
        const enc = device.createCommandEncoder({ label: "farcopy" });
        for (let x = first; x < first + n; x++) {
          const pass = enc.beginRenderPass({ colorAttachments: [{
            view, depthSlice: x, loadOp: "clear", storeOp: "store" }] });
          pass.setPipeline(m === 0 ? field : half);
          pass.setBindGroup(0, group);
          pass.draw(3, 1, 0, x);
          pass.end();
        }
        const ahead = queue.onSubmittedWorkDone().then(() => performance.now());
        queue.submit([enc.finish()]);
        const done = queue.onSubmittedWorkDone().then(() => performance.now());
        const [tAhead, tDone] = await Promise.all([ahead, done]);
        first += n;
        const waitS = (tAhead - from) / 1000;
        n = tauSlabPlanes({ n, ownS: (tDone - tAhead) / 1000, waitS, rest: all - first,
                            elapsedS: (tDone - t0) / 1000, slabS: sharedJobS(waitS) });
        from = tDone;
        onJob?.();
      }
    }
  } catch (err) {
    retireAfterSubmittedWork(device, tex);
    throw err;
  } finally {
    retireAfterSubmittedWork(device, params);
  }
  return { tex, per, levels: size[0] * per };
}
