// The ice's and the rain's shares of the extinction, one value per 2 x 2 x 2 voxels of the
// field, in eight bits: cloudyview/ice_share.py for a file dropped on the
// browser (ingest/worker.js), where that file says why and how. The same
// arithmetic, value for value (tests/app/test_ice_share_parity.py):
//
//   a block's value is its summed ice (or rain) extinction over its summed total,
//   quantized as floor(255 f + 0.5); blocks start at the field's origin, an
//   odd axis ending in a partial block;
//
//   a block with no extinction takes the rounded mean of its nearest
//   neighbours that have some among the 26 (faces, then edges, then
//   corners), looked for inside the array first and across the lateral wrap
//   only for a block with none inside; with none, 0.

"use strict";

export const ICE_VOXELS_PER_VALUE = 2;
export const ICE_QUANT = 255;

/**
 * What a field is made of but droplets, as every host here takes it: whether it
 * has `ice` and `rain`, and `view`, the texture of their shares (uniforms.wgsl
 * kind_shares; sharesFormat). This is a field with neither.
 */
export const ALL_DROPLETS = Object.freeze({ view: null, ice: false, rain: false });

/** The texture's format: the ice's share alone, or with rain the two side by
 *  side. */
export const sharesFormat = (rain) => (rain ? "rg8unorm" : "r8unorm");

/** The two shares (Uint8Array) side by side, as ice_share.py's shares_texels:
 *  the rain's is cut where rounding took the two past the whole. `ice` null for
 *  a field without. */
export function pairShares(ice, rain) {
  const out = new Uint8Array(2 * rain.length);
  for (let i = 0; i < rain.length; i++) {
    const f = ice ? ice[i] : 0;
    out[2 * i] = f;
    out[2 * i + 1] = Math.min(rain[i], ICE_QUANT - f);
  }
  return out;
}

/** The share's [x, y, z] shape for a field of `shape`. */
export function iceShareShape(shape, per = ICE_VOXELS_PER_VALUE) {
  return shape.map((n) => Math.ceil(n / per));
}

// The 26 neighbours by how near they are: faces, edges, corners.
const RINGS = [1, 2, 3].map((k) => {
  const ring = [];
  for (let dx = -1; dx <= 1; dx++)
    for (let dy = -1; dy <= 1; dy++)
      for (let dz = -1; dz <= 1; dz++)
        if (Math.abs(dx) + Math.abs(dy) + Math.abs(dz) === k)
          ring.push([dx, dy, dz]);
  return ring;
});

/**
 * Each block's total, ice and rain extinction, summed in float64 as the voxels
 * arrive in any order. 24 bytes a block: three bytes a voxel of the field.
 */
export class BlockSums {
  constructor(shape, per = ICE_VOXELS_PER_VALUE) {
    this.per = per;
    this.shape = iceShareShape(shape, per);
    const n = this.shape[0] * this.shape[1] * this.shape[2];
    this.total = new Float64Array(n);
    this.ice = new Float64Array(n);
    this.rain = new Float64Array(n);
  }

  /** Voxel (x, y, z) of the field: its extinction and the ice's and rain's
   *  parts. */
  add(x, y, z, sigma, sigmaIce, sigmaRain) {
    for (const [what, part] of [["ice", sigmaIce], ["rain", sigmaRain]]) {
      if (!(sigma >= 0 && part >= 0 && part <= sigma)) {
        throw new Error(
          `The ${what}'s extinction at voxel (${x}, ${y}, ${z}) is ${part} of ` +
          `a total ${sigma}: both must be finite and non-negative, the first ` +
          "no more than the second.");
      }
    }
    const p = this.per;
    const [, cy, cz] = this.shape;
    const i = (Math.floor(x / p) * cy + Math.floor(y / p)) * cz
            + Math.floor(z / p);
    this.total[i] += sigma;
    this.ice[i] += sigmaIce;
    this.rain[i] += sigmaRain;
  }

  /** The shares, [x][y][z] with z fastest, as the texture takes them
   *  (sharesFormat). */
  texels(rain) {
    const of = (part) => shareOfSums(this.total, part, this.shape);
    return rain ? pairShares(of(this.ice), of(this.rain)) : of(this.ice);
  }
}

/** The eight-bit share of each block from its sums, the empty ones filled. */
export function shareOfSums(total, part, shape) {
  const n = total.length;
  const q = new Uint8Array(n);
  const full = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    if (total[i] > 0) {
      full[i] = 1;
      const f = Math.min(Math.max(part[i] / total[i], 0.0), 1.0);
      q[i] = Math.floor(f * ICE_QUANT + 0.5);
    }
  }
  fill(q, full, shape);
  return q;
}

function fill(q, full, [cx, cy, cz]) {
  const at = (x, y, z) => (x * cy + y) * cz + z;
  // Which blocks have a block with cloud within one along every axis:
  // three passes of a running maximum, so that only those search their
  // rings (most of a field's blocks are sky, far from any cloud).
  let near = full.slice();
  const strides = [cy * cz, cz, 1];
  const sizes = [cx, cy, cz];
  for (let a = 0; a < 3; a++) {
    const next = near.slice();
    const s = strides[a];
    for (let i = 0; i < near.length; i++) {
      if (near[i]) continue;
      const c = Math.floor(i / s) % sizes[a];
      if ((c > 0 && near[i - s]) || (c < sizes[a] - 1 && near[i + s])) {
        next[i] = 1;
      }
    }
    near = next;
  }

  const search = (x, y, z, wrap) => {
    for (const ring of RINGS) {
      let sum = 0, count = 0;
      for (const [dx, dy, dz] of ring) {
        let X = x + dx, Y = y + dy;
        const Z = z + dz;
        if (Z < 0 || Z >= cz) continue;
        if (wrap) {
          X = (X + cx) % cx;
          Y = (Y + cy) % cy;
        } else if (X < 0 || X >= cx || Y < 0 || Y >= cy) {
          continue;
        }
        const j = at(X, Y, Z);
        if (full[j]) { sum += q[j]; count += 1; }
      }
      if (count) return Math.floor((sum + Math.floor(count / 2)) / count);
    }
    return -1;
  };

  // Written to a copy: a filled block is never a neighbour another block
  // takes its value from.
  const out = q.slice();
  const todo = new Uint8Array(q.length);
  for (let x = 0; x < cx; x++)
    for (let y = 0; y < cy; y++)
      for (let z = 0; z < cz; z++) {
        const i = at(x, y, z);
        if (full[i]) continue;
        const v = near[i] ? search(x, y, z, false) : -1;
        if (v >= 0) out[i] = v; else todo[i] = 1;
      }
  // Across the lateral wrap, only for the blocks on the lateral faces that
  // found nothing inside: no other block has a neighbour across it.
  for (let x = 0; x < cx; x++)
    for (let y = 0; y < cy; y++) {
      if (x > 0 && x < cx - 1 && y > 0 && y < cy - 1) continue;
      for (let z = 0; z < cz; z++) {
        const i = at(x, y, z);
        if (!todo[i]) continue;
        const v = search(x, y, z, true);
        if (v >= 0) out[i] = v;
      }
    }
  q.set(out);
}
