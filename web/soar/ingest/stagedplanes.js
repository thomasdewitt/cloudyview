// The planes of a field that was read in tiles, as fieldbricks.js takes them.
// Pure array-in / array-out, so node can test it
// (tests/app/test_fieldbricks_js.py).

"use strict";

/**
 * `plane(ix)` of the field `shape` = [nx, ny, nz] whose halves are in
 * `staged`: tiles { x0, y0, z0, local: {x, y, z}, bytes }, z fastest, that
 * cover it. `zLo` is the level of the read the field's first one is, where
 * the read was cropped. Every call makes a new array; a voxel no tile holds
 * is an error.
 */
export function stagedPlanes(staged, [nx, ny, nz], zLo = 0) {
  return (ix) => {
    if (!(ix >= 0 && ix < nx)) {
      throw new Error(`plane ${ix} of a field of ${nx}`);
    }
    const out = new Uint16Array(ny * nz);
    let held = 0;
    for (const { x0, y0, z0, local, bytes } of staged) {
      if (ix < x0 || ix >= x0 + local.x) continue;
      const lo = Math.max(z0, zLo);
      const depth = Math.min(z0 + local.z, zLo + nz) - lo;
      if (depth <= 0) continue;
      let from = (ix - x0) * local.y * local.z + (lo - z0);
      let to = y0 * nz + (lo - zLo);
      for (let y = 0; y < local.y; y++, from += local.z, to += nz) {
        out.set(bytes.subarray(from, from + depth), to);
      }
      held += local.y * depth;
    }
    if (held !== ny * nz) {
      throw new Error(`the tiles hold ${held} of the ${ny * nz} voxels of ` +
                      `plane ${ix}`);
    }
    return out;
  };
}
