// The outer field as its bricks that hold cloud: which bricks those are, the
// rule that chooses between them and one texture of every voxel, and the
// atlas and index a set of them is stored as. shader/fieldbricks.wgsl says
// how a stored brick lies in the atlas and how it is read; the Python twin is
// cloudyview/soar/fieldbricks.py, and tests/app/test_fieldbricks_js.py holds
// the two to the same bytes. fieldstore.js puts the result on the card.
//
// Nothing here touches the GPU, so the ingest worker can use it too.
//
// A field is given as `shape` = [nx, ny, nz] and `plane(ix)`, the ny x nz
// voxels at ix as halves (a Uint16Array, z fastest). Planes are asked for in
// the order of x, some of the first ones again at the end for the wrap; a
// returned plane is held for a brick's thickness, so it must not be reused.

"use strict";

// Voxels along a brick's side: fieldbricks.wgsl FIELD_BRICK_VOXELS.
export const BRICK_VOXELS = 16;
// Voxels along a stored brick's side: its own and the next one on each axis.
export const BRICK_SIDE = BRICK_VOXELS + 1;
// The index's entry for a brick that is not stored: FIELD_BRICK_EMPTY.
export const EMPTY = 0xFFFFFFFF;
// A brick's place in the atlas is three 10-bit counts of bricks.
const ATLAS_BRICKS_MAX = 1023;

// The rule: a field is stored as bricks when no more than this share of its
// bricks hold any extinction. fieldbricks.py says where the number comes
// from; the two are one number.
export const BRICKS_USED_MAX = 0.5;

/** Whether a field with this share of its bricks holding extinction is
 *  stored as bricks (else as one texture of every voxel). */
export function storeAsBricks(usedShare) {
  return usedShare <= BRICKS_USED_MAX;
}

/** Bricks along each axis of a field of `shape` voxels: the last brick of an
 *  axis may reach past the field. */
export function brickCounts(shape) {
  return shape.map((n) => Math.ceil(n / BRICK_VOXELS));
}

/** Bricks along each axis of the atlas that holds `count` of them: as near a
 *  cube as holds them. */
export function atlasCounts(count) {
  let a = 1;
  while (a ** 3 < count) a += 1;
  return [a, a, Math.ceil(count / (a * a))];
}

/** The voxels, along a tiled axis of `n`, that each brick stores: beyond the
 *  last voxel they start again from voxel 0, whether or not the field
 *  tiles (the shader never reads there in one that does not). */
function voxelsOfBricks(n) {
  return Array.from({ length: Math.ceil(n / BRICK_VOXELS) }, (_, b) =>
    Array.from({ length: BRICK_SIDE }, (_, k) => (b * BRICK_VOXELS + k) % n));
}

/** voxelsOfBricks turned round: the bricks each voxel is stored in. */
function bricksOfVoxels(n, members) {
  const out = Array.from({ length: n }, () => []);
  members.forEach((voxels, b) => {
    for (const i of new Set(voxels)) out[i].push(b);
  });
  return out;
}

/**
 * Which bricks of the field hold any extinction, their extra voxels counted:
 * `used`, one byte a brick, [bx, by, bz] in C order; how many do; and their
 * share of all the bricks.
 */
export function occupancy(shape, plane) {
  const [nx, ny, nz] = shape;
  const [bx, by, bz] = brickCounts(shape);
  const xBricks = bricksOfVoxels(nx, voxelsOfBricks(nx));
  const yBricks = bricksOfVoxels(ny, voxelsOfBricks(ny));
  const used = new Uint8Array(bx * by * bz);
  const layer = new Uint8Array(by * bz);      // the bricks this plane marks
  for (let ix = 0; ix < nx; ix++) {
    const p = plane(ix);
    layer.fill(0);
    for (let iy = 0; iy < ny; iy++) {
      const ys = yBricks[iy];
      for (let b = 0; b < bz; b++) {
        if (ys.length === 1 && layer[ys[0] * bz + b]) continue;
        const lo = iy * nz + b * BRICK_VOXELS;
        const hi = Math.min(lo + BRICK_SIDE, (iy + 1) * nz);
        for (let i = lo; i < hi; i++) {
          // Greater than zero, as a half's bits: 1 up to infinity's.
          if (p[i] !== 0 && p[i] <= 0x7c00) {
            for (const y of ys) layer[y * bz + b] = 1;
            break;
          }
        }
      }
    }
    for (const x of xBricks[ix]) {
      const at = x * by * bz;
      for (let i = 0; i < layer.length; i++) used[at + i] |= layer[i];
    }
  }
  const count = used.reduce((a, v) => a + v, 0);
  return { used, count, share: count / used.length };
}

/**
 * Where the bricks `used` (occupancy's) go: `atlas`, its size in bricks, and
 * `index`, a Uint32Array of [bx, by, bz] in C order: EMPTY, or the brick's
 * place as x | y << 10 | z << 20, the stored bricks numbered through `used`
 * in C order and placed z fastest. `textureLimit` is the device's
 * maxTextureDimension3D.
 */
export function brickIndex(used, count, textureLimit) {
  // A field with no extinction anywhere stores no brick: the atlas has the
  // size of one, which nothing is written into and no entry names.
  const [ax, ay, az] = atlasCounts(Math.max(count, 1));
  const most = Math.max(ax, ay, az);
  if (most * BRICK_SIDE > textureLimit || most > ATLAS_BRICKS_MAX) {
    throw new Error(
      `${count} bricks need an atlas of ${ax * BRICK_SIDE} x ` +
      `${ay * BRICK_SIDE} x ${az * BRICK_SIDE} voxels, past this device's ` +
      `3D texture limit of ${textureLimit} on an axis`);
  }
  const index = new Uint32Array(used.length).fill(EMPTY);
  let slot = 0;
  for (let i = 0; i < used.length; i++) {
    if (!used[i]) continue;
    index[i] = (Math.floor(slot / (ay * az)) | (Math.floor(slot / az) % ay) << 10
                | (slot % az) << 20) >>> 0;
    slot += 1;
  }
  return { atlas: [ax, ay, az], index };
}

/**
 * What is wrong with an `index` read from a file, for an atlas of `atlas`
 * bricks that holds `count` of them: words, or null when every brick it
 * names is one the atlas has room for and there are `count`.
 */
export function checkIndex(index, atlas, count) {
  let stored = 0;
  for (const entry of index) {
    if (entry === EMPTY) continue;
    stored += 1;
    if ((entry & 1023) >= atlas[0] || (entry >>> 10 & 1023) >= atlas[1]
        || (entry >>> 20) >= atlas[2]) {
      return `their index names a brick outside an atlas of [${atlas}]`;
    }
  }
  return stored === count ? null
    : `their index names ${stored} bricks, and meta.json says ${count}`;
}

/**
 * Where voxel [ix, iy, iz] of a field of `shape` voxels lies in the atlas
 * `index` (brickIndex's) describes, or null where its brick is not stored:
 * the voxel holds no extinction. The level above it is the next one along z
 * in the atlas too: a stored brick holds it.
 */
export function atlasVoxel(index, shape, voxel) {
  const [, by, bz] = brickCounts(shape);
  const [x, y, z] = voxel.map((i) => Math.floor(i / BRICK_VOXELS));
  const entry = index[(x * by + y) * bz + z];
  if (entry === EMPTY) return null;
  return [entry & 1023, entry >>> 10 & 1023, entry >>> 20].map(
    (place, a) => place * BRICK_SIDE + voxel[a] % BRICK_VOXELS);
}

/**
 * The atlas of the bricks `used` (occupancy's), a layer of bricks along its x
 * at a time: { x, data }, `data` the halves of BRICK_SIDE x (ay BRICK_SIDE) x
 * (az BRICK_SIDE) voxels, z fastest, from voxel x BRICK_SIDE on. Places no
 * brick takes are zero.
 */
export function* atlasLayers(shape, plane, used, atlas) {
  const [, ny, nz] = shape;
  const [bx, by, bz] = brickCounts(shape);
  const xVoxels = voxelsOfBricks(shape[0]);
  const yVoxels = voxelsOfBricks(ny);
  const [, ay, az] = atlas;
  const perLayer = ay * az;
  const rowLength = az * BRICK_SIDE;
  const planeLength = ay * BRICK_SIDE * rowLength;
  let data = null, slot = 0;
  let held = new Map();                        // this brick layer's x planes
  for (let x = 0; x < bx; x++) {
    if (!used.subarray(x * by * bz, (x + 1) * by * bz).includes(1)) continue;
    const planes = new Map(xVoxels[x].map((ix) => [ix, held.get(ix)]));
    for (const [ix, p] of planes) if (!p) planes.set(ix, plane(ix));
    held = planes;
    for (let y = 0; y < by; y++) {
      for (let z = 0; z < bz; z++) {
        if (!used[(x * by + y) * bz + z]) continue;
        data ??= new Uint16Array(BRICK_SIDE * planeLength);
        const place = slot % perLayer;
        const to = Math.floor(place / az) * BRICK_SIDE * rowLength
                   + (place % az) * BRICK_SIDE;
        const z0 = z * BRICK_VOXELS;
        // Past the field's top the last level is stored again.
        const own = Math.min(BRICK_SIDE, nz - z0);
        for (let i = 0; i < BRICK_SIDE; i++) {
          const p = planes.get(xVoxels[x][i]);
          for (let j = 0; j < BRICK_SIDE; j++) {
            const from = yVoxels[y][j] * nz + z0;
            const o = to + i * planeLength + j * rowLength;
            for (let k = 0; k < own; k++) data[o + k] = p[from + k];
            for (let k = own; k < BRICK_SIDE; k++) data[o + k] = p[from + own - 1];
          }
        }
        slot += 1;
        if (slot % perLayer === 0) {
          yield { x: slot / perLayer - 1, data };
          data = null;
        }
      }
    }
  }
  if (data) yield { x: Math.floor(slot / perLayer), data };
}
