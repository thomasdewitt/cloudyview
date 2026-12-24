/**
 * The heights of a field's levels, as the renderers read them: the browser's
 * twin of cloudyview/levels.py, whose docstring says what the levels and
 * the height table are. Each function here is the one of the same name
 * there, in the same float64 arithmetic in the same order, so the tables
 * the two build are the same to the byte (tests/app/test_levels_js.py).
 *
 * In short: level i is at its own height z[i], the field is linear in
 * height between neighbouring levels, and the box runs half a layer beyond
 * the outermost levels. Where the levels are even the shaders compile
 * without any of this (UNEVEN_LEVELS false); otherwise the hosts bind
 * heightTable(z), which volume.wgsl's level_coord_z and level_height read.
 */

/** The answer to "which coordinate units?" that says they are none
 *  (ingest/netcdf.js findCoordinate): the numbers count levels, so they place
 *  nothing, and the spacing is asked for instead. */
export const LEVEL_NUMBERS = "levels";

// levels.EVEN_TOLERANCE, TABLE_WIDTH and BINS_PER_THINNEST.
export const EVEN_TOLERANCE = 1e-3;
export const TABLE_WIDTH = 4096;
export const BINS_PER_THINNEST = 3;

const FLOAT32_EPS = 2 ** -23;

/** `z` as an array of numbers, refused unless they ascend strictly. */
export function checkLevels(z) {
  if (!z || typeof z.length !== "number" || z.length < 2) {
    throw new Error("the levels are a list of two heights or more; got " +
                    `${z?.length ?? "none"}`);
  }
  const out = Array.from(z, Number);
  if (!out.every(Number.isFinite)) {
    throw new Error("the levels' heights must be finite");
  }
  for (let i = 1; i < out.length; i++) {
    if (!(out[i] - out[i - 1] > 0)) {
      throw new Error("the levels' heights must ascend; flip the field " +
                      "along z where they descend");
    }
  }
  return out;
}

/** The box's bottom and top: half a layer beyond the outermost levels. */
export function boxZ(z) {
  z = checkLevels(z);
  const n = z.length;
  return [z[0] - 0.5 * (z[1] - z[0]), z[n - 1] + 0.5 * (z[n - 1] - z[n - 2])];
}

/** Whether the levels are evenly spaced, to EVEN_TOLERANCE of a layer. */
export function isEven(z) {
  z = checkLevels(z);
  const n = z.length;
  const step = (z[n - 1] - z[0]) / (n - 1);
  let worst = 0;
  for (let i = 0; i < n; i++) {
    worst = Math.max(worst, Math.abs(z[i] - (z[0] + step * i)));
  }
  return worst <= EVEN_TOLERANCE * step;
}

/** Whether heights `z` (or null, for even levels) need a height table. */
export function uneven(z) {
  return z != null && !isEven(z);
}

/** The heights of `n` even levels filling a box from `bottom` to `top`. */
export function evenLevels(n, bottom, top) {
  const step = (top - bottom) / n;
  return Array.from({ length: n }, (_, i) => bottom + (i + 0.5) * step);
}

/**
 * `z`, checked as the heights of the `n` levels of a box from `bottom` to
 * `top`: as many as the field has, with the box's faces half a layer beyond
 * the outermost (to float32's rounding of the faces).
 */
export function checkBox(z, bottom, top, n) {
  z = checkLevels(z);
  if (z.length !== n) {
    throw new Error(`the field has ${n} levels and ${z.length} heights ` +
                    "were given");
  }
  const [lo, hi] = boxZ(z);
  const slack = 4 * FLOAT32_EPS * Math.max(Math.abs(lo), Math.abs(hi), 1.0);
  if (Math.abs(lo - bottom) > slack || Math.abs(hi - top) > slack) {
    throw new Error(
      `the box's z faces (${bottom}, ${top}) are not half a layer beyond ` +
      `the outermost levels, which puts them at (${lo}, ${hi})`);
  }
  return z;
}

// numpy's searchsorted on an ascending array: "left" counts the entries
// below v, "right" the entries at or below it.
function searchLeft(a, v) {
  let lo = 0, hi = a.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (a[mid] < v) lo = mid + 1; else hi = mid;
  }
  return lo;
}
function searchRight(a, v) {
  let lo = 0, hi = a.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (a[mid] <= v) lo = mid + 1; else hi = mid;
  }
  return lo;
}
const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);

/** The heights of a field's levels and of its nest's where either's are
 *  uneven, else [null, null]: one switch says how both are read, so then one
 *  whose levels are even, or whose heights are not known, is given the even
 *  ones of its box. */
export function pairLevels({ shape, bmin, bmax, zLevels, nest }) {
  const checked = (f, z) => (z == null ? null
    : checkBox(z, f.bmin[2], f.bmax[2], f.shape[2]));
  const outer = checked({ shape, bmin, bmax }, zLevels);
  const inner = nest && checked(nest, nest.zLevels);
  if (!((outer && uneven(outer)) || (inner && uneven(inner)))) return [null, null];
  return [outer ?? evenLevels(shape[2], bmin[2], bmax[2]),
          nest && (inner ?? evenLevels(nest.shape[2], nest.bmin[2], nest.bmax[2]))];
}

/** The data coordinate along z of height `h`, in float64. */
export function coordZ(z, h) {
  z = checkLevels(z);
  const i = clamp(searchRight(z, h) - 1, 0, z.length - 2);
  return i + (h - z[i]) / (z[i + 1] - z[i]);
}

/** The height of data coordinate `g`: coordZ inverted, in float64. */
export function heightAt(z, g) {
  z = checkLevels(z);
  const i = clamp(Math.floor(g), 0, z.length - 2);
  return z[i] + (g - i) * (z[i + 1] - z[i]);
}

/** The least spacing of neighbouring levels (m). */
export function thinnest(z) {
  z = checkLevels(z);
  let least = Infinity;
  for (let i = 1; i < z.length; i++) least = Math.min(least, z[i] - z[i - 1]);
  return least;
}

/** The heights (m) of `count` bricks of `brick` levels each from the bottom
 *  of the box (pathtrace.wgsl pt_brick_face_z). */
export function brickHeights(z, brick, count) {
  z = checkLevels(z);
  const out = [];
  let below = heightAt(z, -0.5);
  for (let k = 1; k <= count; k++) {
    const face = heightAt(z, k * brick - 0.5);
    out.push(face - below);
    below = face;
  }
  return out;
}

/**
 * The height table for levels at heights `z`: { data: Float32Array of
 * rows * width * 4, width, rows }, an rgba32float texture of size
 * (width, rows). levels.height_table says what each texel holds.
 */
export function heightTable(z) {
  z = checkLevels(z);
  const n = z.length;
  const [bottom, top] = boxZ(z);
  const span = top - bottom;
  const need = Math.ceil(BINS_PER_THINNEST * span / thinnest(z));
  const width = Math.max(n, Math.min(need, TABLE_WIDTH));
  const rows = Math.ceil(need / width);
  const bins = width * rows;
  const step = span / bins;
  const gaps = [];
  for (let i = 1; i < n; i++) gaps.push(z[i] - z[i - 1]);
  const slopes = gaps.map((d) => 1.0 / d);
  const inner = z.slice(1, n - 1);

  const data = new Float32Array((rows + 1) * width * 4);
  for (let k = 0; k < bins; k++) {
    const lo = bottom + (k - 0.5) * step;
    const hi = bottom + (k + 1.5) * step;
    const first = searchLeft(inner, lo);
    const past = searchRight(inner, hi);
    if (past - first > 1) {
      throw new Error("a bin holds two levels; BINS_PER_THINNEST is too small");
    }
    const o = 4 * k;
    if (past > first) {
      const j = first + 1;
      data[o] = z[j]; data[o + 1] = j;
      data[o + 2] = slopes[j - 1]; data[o + 3] = slopes[j];
    } else {
      const middle = bottom + (k + 0.5) * step;
      const seg = clamp(searchRight(z, middle) - 1, 0, n - 2);
      data[o] = middle;
      data[o + 1] = seg + (middle - z[seg]) / (z[seg + 1] - z[seg]);
      data[o + 2] = slopes[seg]; data[o + 3] = slopes[seg];
    }
  }
  const last = 4 * rows * width;
  for (let i = 0; i < n; i++) {
    const o = last + 4 * i;
    data[o] = z[i];
    data[o + 1] = i < n - 1 ? gaps[i] : z[n - 1] - z[n - 2];
    data[o + 2] = i > 0 ? gaps[i - 1] : z[1] - z[0];
  }
  return { data, width, rows: rows + 1 };
}

/** heightTable as an rgba32float texture for `device`, bound to be read
 *  with textureLoad (uniforms.wgsl bindings 9 and 10). */
export function heightTableTexture(device, table, label = "soar-level-z") {
  const texture = device.createTexture({
    label, size: [table.width, table.rows, 1], dimension: "2d",
    format: "rgba32float",
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  device.queue.writeTexture(
    { texture }, table.data,
    { bytesPerRow: table.width * 16, rowsPerImage: table.rows },
    [table.width, table.rows, 1]);
  return texture;
}

/** The 1x1 stand-in bound at 9 and 10 where no table is read. */
export function heightTableDummy(device) {
  return heightTableTexture(
    device, { data: new Float32Array(4), width: 1, rows: 1 },
    "soar-level-z-absent");
}
