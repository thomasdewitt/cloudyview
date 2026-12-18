// The outer field on the card, as the shaders read it: one texture of every
// voxel, or the atlas and index of its bricks that hold cloud
// (fieldbricks.js). The twin of cloudyview/soar/fieldbricks.py's FieldStore.

"use strict";

import { createVolumeTexture, writeVolumeSlab } from "./volumetexture.js";
import {
  BRICK_SIDE, EMPTY, atlasLayers, atlasVoxel, brickCounts, brickIndex,
  occupancy, storeAsBricks,
} from "./fieldbricks.js";

export class FieldStore {
  /**
   * `shape` the field's size in voxels [nx, ny, nz]; `texture` (binding 1)
   * every voxel of it, or its bricks' atlas; `index`, with bricks, their
   * index as fieldbricks.js brickIndex makes it, kept beside its texture
   * (binding 11) for the code that looks a voxel up, else null.
   *
   * `shape` is row 21 of the uniform block, and `bricks`, whether the field
   * is stored as its bricks, the switch FIELD_BRICKS of every module that
   * samples it (uniforms.wgsl).
   */
  constructor({ shape, texture, index, indexTexture }) {
    this.shape = [...shape];
    this.bricks = index !== null;
    this.index = index;
    this.texture = texture;
    this.indexTexture = indexTexture;
    this.view = texture.createView();
    this.indexView = indexTexture.createView();
  }

  /** What the field holds on the card, in bytes. */
  get bytes() {
    const t = this.texture;
    return t.width * t.height * t.depthOrArrayLayers * 2
      + (this.bricks ? this.index.byteLength : 0);
  }

  /**
   * Two texels of `texture`, one after the other along z, that hold voxel
   * [ix, iy, iz]: the `origin` of the pair for a copy, and which of them
   * (`at`, 0 or 1) is the voxel. Null where the field holds nothing there
   * and stores nothing. Two because a copy moves at least four bytes.
   */
  texelPair([ix, iy, iz]) {
    let voxel = [ix, iy, iz], at = 0;
    if (this.bricks) {
      voxel = atlasVoxel(this.index, this.shape, voxel);
      if (!voxel) return null;
    } else {
      at = iz - Math.min(iz, this.shape[2] - 2);
    }
    const [x, y, z] = voxel;
    return { origin: { x: z - at, y, z: x }, at };
  }

  destroy() {
    this.texture.destroy();
    this.indexTexture.destroy();
  }
}

/**
 * The textures of a field of `shape` voxels, empty: for every voxel, or with
 * `packing` for its bricks ({ atlas, index }, brickIndex's), whose index is
 * written here. The caller writes the field, or the atlas, into `texture`
 * (writeVolumeSlab). Throws, with nothing kept, where the card has no room.
 */
export async function createFieldStore(device, shape, packing, label) {
  const index = packing?.index ?? null;
  const counts = packing ? brickCounts(shape) : [1, 1, 1];
  if (index && index.length !== counts[0] * counts[1] * counts[2]) {
    throw new Error(`an index of ${index.length} bricks is not that of a ` +
                    `field of ${shape.join(" x ")} voxels`);
  }
  const texture = await createVolumeTexture(
    device, packing ? packing.atlas.map((n) => n * BRICK_SIDE) : shape, label);
  const [bx, by, bz] = counts;
  const indexTexture = device.createTexture({
    label: "soar-field-bricks", size: [bz, by, bx], dimension: "3d",
    format: "r32uint",
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
  writeVolumeSlab(device, indexTexture, index ?? new Uint32Array([EMPTY]),
                  [0, 0, 0], [bz, by, bx]);
  return new FieldStore({ shape, texture, index, indexTexture });
}

/**
 * A field held whole in memory, `halves` (a Uint16Array, z fastest), on the
 * card in the form storeAsBricks chooses for it, or the one `bricks` says
 * (true or false).
 */
export async function storeField(device, shape, halves, label,
                                 { bricks = null } = {}) {
  const [, ny, nz] = shape;
  const plane = (ix) => halves.subarray(ix * ny * nz, (ix + 1) * ny * nz);
  const { used, count, share } = occupancy(shape, plane);
  if (!(bricks ?? storeAsBricks(share))) {
    const store = await createFieldStore(device, shape, null, label);
    writeVolumeSlab(device, store.texture, halves, [0, 0, 0],
                    [nz, ny, shape[0]]);
    return store;
  }
  const packing = brickIndex(used, count, device.limits.maxTextureDimension3D);
  const store = await createFieldStore(device, shape, packing, label);
  for (const layer of atlasLayers(shape, plane, used, packing.atlas)) {
    writeAtlasLayer(device, store, layer);
  }
  return store;
}

/** Write one of atlasLayers' layers into `store`. */
export function writeAtlasLayer(device, store, { x, data }) {
  const t = store.texture;
  writeVolumeSlab(device, t, data, [0, 0, x * BRICK_SIDE],
                  [t.width, t.height, BRICK_SIDE]);
}
