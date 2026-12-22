// witness's light as soar reads it from a file: the twin of
// cloudyview/soar/lightfile.py, whose head says what the file holds and
// why. parseLight gives the same object lightmarch.js's marchLightOf makes
// of a light computed in the page, so LightMarcher draws both alike.

"use strict";

import { uneven } from "./levels.js";

export const SCHEMA = "cloudyview.witness.light";
export const FORMAT = 1;
const MAGIC = "CVWLIGHT";
const ALIGN = 8;
const SHUFFLED = "planar-byte-shuffle";
const INTERLEAVED = "interleaved";

/** A half-precision section's values, channels interleaved, from its
 *  planar, byte-shuffled bytes. */
function unshuffle(bytes, shape) {
  const channels = shape[shape.length - 1];
  const n = shape.slice(0, -1).reduce((a, b) => a * b, 1);
  if (bytes.byteLength !== 2 * n * channels) {
    throw new Error(`a section of ${n * channels} halves is ${bytes.byteLength} bytes`);
  }
  const out = new Uint16Array(n * channels);
  for (let c = 0; c < channels; c++) {
    const lo = 2 * n * c;
    const hi = lo + n;
    for (let i = 0; i < n; i++) {
      out[i * channels + c] = bytes[lo + i] | (bytes[hi + i] << 8);
    }
  }
  return out;
}

function section(bytes, base, s) {
  const at = base + s.offset;
  const raw = bytes.subarray(at, at + s.bytes);
  if (raw.byteLength !== s.bytes) throw new Error("this light file is cut short");
  if (s.dtype === "float16" && s.encoding === SHUFFLED) return unshuffle(raw, s.shape);
  if (s.dtype === "float32" && s.encoding === INTERLEAVED) {
    return new Float32Array(raw.slice().buffer);
  }
  throw new Error(`a light file's section is ${s.dtype} ${s.encoding}, which this does not read`);
}

/**
 * The light in a file's bytes after gunzip: the march's light (lightmarch.js
 * marchLightOf's object), with the file's header as `header`.
 */
export function parseLight(bytes) {
  const magic = new TextDecoder().decode(bytes.subarray(0, MAGIC.length));
  if (magic !== MAGIC) throw new Error("this is not a file of witness's light");
  const n = new DataView(bytes.buffer, bytes.byteOffset + MAGIC.length, 4)
    .getUint32(0, true);
  const start = MAGIC.length + 4;
  const h = JSON.parse(new TextDecoder().decode(bytes.subarray(start, start + n)));
  if (h.schema !== SCHEMA || h.format !== FORMAT) {
    throw new Error(`this light file is ${h.schema} format ${h.format}; soar ` +
                    `reads ${SCHEMA} format ${FORMAT}`);
  }
  const base = start + n + ((ALIGN - ((start + n) % ALIGN)) % ALIGN);
  const s = h.sections;
  const levels = h.levels;
  if (s.profile.shape[0] !== levels) throw new Error("the light's profile is not its levels'");
  if (!Array.isArray(h.sea_down) || h.sea_down.length !== 3) {
    throw new Error("this light file does not hold the light into the water " +
                    "(sea_down): it was made before the march took it; make it " +
                    "again (tools/demo_light.py)");
  }
  return {
    header: h,
    field: null,
    shape: h.field.shape, bmin: h.field.bmin, bmax: h.field.bmax,
    periodic: h.field.periodic, zLevels: h.field.z_levels ?? null,
    hasIce: h.field.has_ice, demo: h.demo ?? null, floor: h.floor,
    sunAzimuth: h.sun.azimuth, sunElevation: h.sun.elevation,
    sunHalfAngleDeg: h.sun.half_angle_deg, sunIrradiance: h.sun.irradiance,
    cellVoxels: h.cell_voxels, cellDims: h.cell_dims, phase: h.phase,
    ice: h.ice, air: h.air, margin: h.margin, levelDz: h.level_dz, levels,
    airGridDims: h.grid.dims, airGridCell: h.grid.cell, airGridLo: h.grid.lo,
    photons: h.photons, rounds: h.rounds, seed: h.seed, seaDown: h.sea_down,
    flux: section(bytes, base, s.flux), j: section(bytes, base, s.j),
    grid: section(bytes, base, s.grid), profile: section(bytes, base, s.profile),
  };
}

/** A light file at `url`, fetched and inflated; onProgress(share) counts
 *  the bytes off the wire. */
export async function fetchLight(url, { onProgress = null, signal = null } = {}) {
  const response = await fetch(url, { signal });
  if (!response.ok) throw new Error(`Could not fetch ${url} (HTTP ${response.status}).`);
  const total = Number(response.headers.get("content-length")) || 0;
  let received = 0;
  let stream = response.body;
  if (onProgress && total) {
    stream = stream.pipeThrough(new TransformStream({
      transform(chunk, controller) {
        received += chunk.length;
        onProgress(received / total);
        controller.enqueue(chunk);
      },
    }));
  }
  const raw = await new Response(stream.pipeThrough(new DecompressionStream("gzip")))
    .arrayBuffer();
  return parseLight(new Uint8Array(raw));
}

/**
 * A pass-through for the bytes of a gzip file as they come off the wire,
 * which keeps the file's trailer: the CRC-32 of what it inflates to and
 * that length mod 2^32, the last 8 bytes. `stream` goes before the
 * decompressor; trailer() is { bytes, crc32, isize } once the file has run
 * through it.
 */
export function gzipTrailerTap() {
  let bytes = 0;
  let tail = new Uint8Array(0);
  const stream = new TransformStream({
    transform(chunk, controller) {
      bytes += chunk.length;
      const joined = new Uint8Array(tail.length + chunk.length);
      joined.set(tail, 0);
      joined.set(chunk, tail.length);
      tail = joined.slice(Math.max(joined.length - 8, 0));
      controller.enqueue(chunk);
    },
  });
  const trailer = () => {
    // A gzip member is at least its 10-byte header and 8-byte trailer.
    if (bytes < 18) {
      throw new Error(`a gzip file of ${bytes} bytes has no trailer to read`);
    }
    const view = new DataView(tail.buffer, tail.byteOffset, 8);
    return { bytes, crc32: view.getUint32(0, true), isize: view.getUint32(4, true) };
  };
  return { stream, trailer };
}

/**
 * The ready-made lights a demo's meta.json names (its "lights": each
 * lightfile.py write_light's block, the first the one flown first), checked
 * for the one format this reader knows. [] for a demo without any.
 */
export function demoLights(meta) {
  const lights = meta.lights ?? [];
  if (!Array.isArray(lights)) throw new Error("meta.json's lights is not a list");
  const want = `${SCHEMA}.${FORMAT}`;
  for (const block of lights) {
    if (block.format !== want) {
      throw new Error(`a lighting of this case is ${block.format}; this ` +
                      `viewer reads ${want}`);
    }
    if (block.compression !== "gzip") {
      throw new Error(`a lighting of this case is compressed as ` +
                      `${block.compression}; this viewer reads gzip`);
    }
  }
  return lights;
}

/**
 * Raise unless `light` (parseLight's) was made for the demo whose meta.json
 * is `meta`, read from the files whose gzip trailers were `trailers`
 * ({volume, ice}: {bytes, crc32}; ice null when it was not fetched, as it
 * is not until it is needed). The field's file is the one the page
 * downloads: for a demo stored as bricks, their atlas (meta.volume.bricks).
 */
export function requireDemo(light, meta, trailers) {
  const v = meta.volume;
  const same = (a, b) => a.length === b.length && a.every((x, k) => x === b[k]);
  const why = [];
  if (!same(light.shape, v.shape_xyz)) why.push(`shape ${light.shape} vs ${v.shape_xyz}`);
  if (!same(light.bmin, v.bmin) || !same(light.bmax, v.bmax)) why.push("box");
  // An older demo without the key tiled, as the app reads it (scene.js).
  if (light.periodic !== (meta.periodic ?? true)) why.push("tiling");
  if (light.hasIce !== Boolean(meta.ice)) why.push("ice");
  // Even heights are the box's own, whether the file spells them out or not:
  // a demo given its heights after it was lit keeps its lighting.
  const [z, zl] = [v.z_levels, light.zLevels].map((l) => (uneven(l) ? l : null));
  if ((z === null) !== (zl === null) || (z && !same(z, zl))) why.push("levels");
  const files = light.demo;
  if (!files) {
    why.push("the light names no demo files");
  } else {
    for (const key of ["volume", "ice"]) {
      const want = files[key];
      const block = (key === "volume" ? v.bricks : null) ?? meta[key] ?? null;
      if ((want === null) !== (block === null)) { why.push(key); continue; }
      if (want === null) continue;
      if (want.file !== block.file || want.bytes !== block.bytes ||
          want.bytes_uncompressed !== block.bytes_uncompressed) {
        why.push(`${key} file`);
        continue;
      }
      const seen = trailers?.[key];
      if (seen && (seen.bytes !== want.bytes || seen.crc32 !== want.crc32)) {
        why.push(`${key} CRC-32`);
      }
    }
  }
  if (why.length) {
    throw new Error(`this lighting was made for another version of this case ` +
                    `(${why.join("; ")})`);
  }
}
