// Resident GPU resources for one scene: the extinction field (fieldstore.js:
// every voxel of it, or its bricks that hold cloud), an optional finer nest,
// the surface (the sea's or the city's tile), and the geometry the uniform
// block needs.
//
// A volume's texture layout is the one piece here worth stating plainly.
// A C-order (nx, ny, nz) array already has z varying fastest, so it maps onto
// a 3D texture of width nz, height ny, depth nx with no reshuffling at all;
// the shader (volume.wgsl) swizzles its sample coordinates to match. Nothing
// is padded: voxel i is texel i. The boundary behaviour — glimpse's linear
// taper into zero, and the periodic wrap — is a sampler
// address mode plus an analytic window in the shader (sample_level), which
// is exact and does not cost a 2048-cell axis the two ghost texels that would
// put it over a browser's 3D texture limit.

"use strict";

import { voxelSizes, validateNestContainment }
  from "./field.js";
import * as K from "./constants.js";
import { checkBox } from "./levels.js";
import { worldToRelative } from "./camera.js";
import { fromHalf } from "./half.js";
import { gzipTrailerTap } from "./lightfile.js";
import { BRICK_SIDE, BRICK_VOXELS, brickCounts, checkIndex }
  from "./fieldbricks.js";
import { createFieldStore } from "./fieldstore.js";
import { pairShares, sharesFormat } from "./iceshare.js";
import { VOLUME_TEXEL_BYTES, createVolumeTexture, streamWholeVolume }
  from "./volumetexture.js";

async function fetchBytes(url, onProgress, decompress = null) {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Could not fetch ${url} (HTTP ${response.status}).`);
  }
  const total = Number(response.headers.get("content-length")) || 0;
  if (!onProgress || !total || !response.body) {
    const raw = await response.arrayBuffer();
    if (!decompress) return new Uint8Array(raw);
    return new Uint8Array(await new Response(
      new Blob([raw]).stream().pipeThrough(new DecompressionStream(decompress))
    ).arrayBuffer());
  }
  // Progress counts bytes off the wire, so it has to be measured BEFORE the
  // decompressor — content-length is the compressed size, and counting
  // inflated bytes against it would run the bar to several hundred percent.
  let received = 0;
  const counted = response.body.pipeThrough(new TransformStream({
    transform(chunk, controller) {
      received += chunk.length;
      onProgress(received / total);
      controller.enqueue(chunk);
    },
  }));
  const stream = decompress
    ? counted.pipeThrough(new DecompressionStream(decompress))
    : counted;
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

/**
 * Open a URL as a stream of decompressed bytes, without ever buffering the
 * whole body. Progress counts bytes off the wire (compressed), for the same
 * reason as in fetchBytes above. `tap`, a TransformStream, sees those bytes
 * before the decompressor (lightfile.js gzipTrailerTap).
 */
async function fetchDecompressedStream(url, onProgress, decompress = null,
                                       tap = null) {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Could not fetch ${url} (HTTP ${response.status}).`);
  }
  if (!response.body) {
    throw new Error(`Could not fetch ${url}: the response has no body.`);
  }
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
  if (tap) stream = stream.pipeThrough(tap);
  return decompress
    ? stream.pipeThrough(new DecompressionStream(decompress))
    : stream;
}

// Channels per texel of each surface-tile format (soar/surfaces.py
// SURFACE_FORMAT_CHANNELS): the ocean and the city are rgba16float.
const SURFACE_FORMAT_CHANNELS = { rgba16float: 4 };

/**
 * One stored mip level -> the interleaved texel bytes the texture wants.
 * A level is either the texels themselves, or (encoding
 * "planar-byte-shuffle", the ocean's) each channel's plane with every half
 * float's low bytes before its high bytes, the arrangement that lets gzip
 * see a smooth field's smoothness. Twin of soar/surfaces.py
 * decode_surface_level.
 */
export function decodeSurfaceLevel(bytes, side, meta) {
  const format = meta.format ?? "rgba16float";
  const channels = SURFACE_FORMAT_CHANNELS[format];
  if (!channels) throw new Error(`unknown surface-tile format '${format}'.`);
  const texels = side * side;
  if (bytes.byteLength !== texels * channels * 2) {
    throw new Error(
      `a ${side}x${side} ${format} level is ${texels * channels * 2} bytes; ` +
      `this one is ${bytes.byteLength}.`);
  }
  const encoding = meta.encoding ?? "interleaved";
  if (encoding === "interleaved") return bytes;
  if (encoding !== "planar-byte-shuffle") {
    throw new Error(`unknown surface-tile encoding '${encoding}'.`);
  }
  const out = new Uint8Array(bytes.byteLength);
  for (let c = 0; c < channels; c++) {
    const lo = bytes.subarray((2 * c) * texels, (2 * c + 1) * texels);
    const hi = bytes.subarray((2 * c + 1) * texels, (2 * c + 2) * texels);
    for (let i = 0, o = 2 * c; i < texels; i++, o += 2 * channels) {
      out[o] = lo[i];
      out[o + 1] = hi[i];
    }
  }
  return out;
}

/**
 * A binding-3 surface tile: the ocean's wave slopes (rgba16float) or the
 * night city's density tile (rgba16float) — one mip-chain loader, each tile's meta
 * saying its format, files, encoding and compression. The texel size is
 * dx_m (the ocean's) or cell_m.
 * Field-independent, so each ships with the tool and is loaded once per
 * session.
 *
 * `schema` is the meta.json schema the caller's shader decodes
 * (constants.js SURFACE_TILE_SCHEMAS); anything else is refused. The deploy
 * copies tile directories through unfingerprinted, so the cache-safety is
 * here instead: meta.json is always revalidated, and the bins are fetched
 * under the schema as a version query, so a schema bump is a new URL for
 * every edge and browser cache while a stale meta.json fails loudly rather
 * than pairing a new shader with an old tile.
 */
export async function loadOceanTile(device, baseUrl, onProgress,
                                    { keepCells = false, schema } = {}) {
  if (!schema) {
    throw new Error(`loadOceanTile(${baseUrl}) needs the schema it expects.`);
  }
  const meta = await (await fetch(`${baseUrl}/meta.json`,
                                  { cache: "no-cache" })).json();
  if (meta.schema !== schema) {
    throw new Error(
      `${baseUrl}/meta.json is schema ${JSON.stringify(meta.schema)}; this ` +
      `soar reads ${schema}. The tile and the app are from different ` +
      "releases — reload the page; if it persists the deploy is mixed.");
  }
  const version = `?v=${encodeURIComponent(meta.schema)}`;
  let cells = null;
  const format = meta.format ?? "rgba16float";
  const channels = SURFACE_FORMAT_CHANNELS[format];
  const files = meta.files
    ?? Array.from({ length: meta.mips }, (_, k) => `fif_mip${k}.bin`);
  // Checked before anything is allocated, and outside the try below: the
  // return reads them.
  const dx = meta.dx_m ?? meta.cell_m;
  if (!(dx > 0)) {
    throw new Error(
      `${baseUrl}/meta.json names neither dx_m nor cell_m; the tile has ` +
      "no texel size.");
  }
  const clockPeriod = tileClockPeriod(meta, baseUrl);
  // The surface is the one whose schema this is (checked above).
  const surface = Object.keys(K.SURFACE_TILE_SCHEMAS)
    .find((k) => K.SURFACE_TILE_SCHEMAS[k] === schema);
  if (!surface) {
    throw new Error(`loadOceanTile(${baseUrl}): ${schema} is no surface's ` +
                    "schema (constants.js SURFACE_TILE_SCHEMAS).");
  }
  const texture = device.createTexture({
    label: `${baseUrl}-surface-tile`,
    size: [meta.n, meta.n, 1],
    format,
    mipLevelCount: meta.mips,
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  // From here the tile exists on the card and nothing else holds it: a
  // download or decode that fails part-way must give it back, or every
  // retry abandons another mip chain.
  try {
    for (let level = 0; level < meta.mips; level++) {
      const n = Math.max(1, meta.n >> level);
      const url = `${baseUrl}/${files[level]}${version}`;
      const stored = meta.compression === "gzip"
        ? new Uint8Array(await new Response(
            await fetchDecompressedStream(url, null, "gzip")).arrayBuffer())
        : await fetchBytes(url);
      const bytes = decodeSurfaceLevel(stored, n, meta);
      // The city minimap draws the same cascade the shader raises buildings
      // out of, and the flight collider (collide.js) stands the same
      // buildings up again on the CPU, so both read the SAME bytes rather
      // than fetching anything of their own: level 0 is one texel per block,
      // which is the resolution the districts actually have. Decoded on the
      // way past and the fp16 dropped; all four channels city_build reads —
      // density, rank, and the lot and street words — are kept.
      if (keepCells && level === 0) {
        const halves = new Uint16Array(
          bytes.buffer, bytes.byteOffset, bytes.byteLength / 2);
        const density = new Float32Array(n * n);
        const rank = new Float32Array(n * n);
        const lot = new Float32Array(n * n);
        const street = new Float32Array(n * n);
        for (let i = 0; i < n * n; i++) {
          density[i] = fromHalf(halves[i * 4]);
          rank[i] = fromHalf(halves[i * 4 + 1]);
          lot[i] = fromHalf(halves[i * 4 + 2]);
          street[i] = fromHalf(halves[i * 4 + 3]);
        }
        cells = { n, cellM: meta.dx_m ?? meta.cell_m, density, rank, lot,
                  street };
      }
      device.queue.writeTexture(
        { texture, mipLevel: level },
        bytes,
        { bytesPerRow: n * channels * 2, rowsPerImage: n },
        [n, n, 1],
      );
      onProgress?.((level + 1) / meta.mips);
    }
    if (keepCells && !cells) {
      throw new Error(
        `${baseUrl} was asked for its block cells and has no mip 0 to take ` +
        "them from.");
    }
  } catch (err) {
    texture.destroy();
    throw err;
  }
  return {
    view: texture.createView(),
    texture,
    dx,
    tileExtent: meta.tile_extent_m,
    // A tile-bound surface is a pure function of its tile, so its surface
    // frame folds at a whole number of tiles, invisibly (constants.js
    // SURFACE_FRAME_TILES: the sea's 16, the district's one).
    surfacePeriod: K.SURFACE_FRAME_TILES[surface] * meta.tile_extent_m,
    // The surface's clock: the period its animation repeats at (the city's
    // steam), where the scene clock wraps, or null where nothing moves.
    clockPeriod,
    maxLod: meta.mips - 1,
    cells,
    meta,
  };
}

/** A tile's clock_period_s: a positive period, or null for a surface with
 *  no clock. Missing is an error, not a surface without a clock
 *  (soar/surfaces.py surface_clock_period_s is the twin). */
export function tileClockPeriod(meta, baseUrl) {
  if (!("clock_period_s" in meta)) {
    throw new Error(`${baseUrl}/meta.json has no clock_period_s (a period ` +
                    "in seconds, or null for a surface with no clock).");
  }
  const period = meta.clock_period_s;
  if (period !== null && !(period > 0)) {
    throw new Error(`${baseUrl}/meta.json clock_period_s must be positive ` +
                    `or null; got ${JSON.stringify(period)}.`);
  }
  return period;
}

/**
 * A world position in the city tile's own frame, or null off a city scene.
 *
 * This is the shader's city_fold_xy (city/layout.wgsl) and nothing else:
 *
 *     q = (xy - u.surface_offset) / u.tile_extent
 *
 * of which only the fractional part selects a block. So the city
 * coordinate of a camera is `(worldXY - cityOffsetM) mod tileExtent`,
 * folded into `[0, tileExtent)`,
 * and z is world z unchanged (the tile is 2D; CITY_GROUND_Z is world).
 *
 * The fold is what makes the number worth showing. Relative coordinates
 * measure across the CLOUD box, so the same relative triple lands in a
 * different district under every differently-sized field; the tile frame is
 * fixed in world metres and periodic, so this triple names one place in the
 * city whatever field is flying over it.
 *
 * Callers must pass the scene's own `cityOffsetM` and `oceanTileExtent` —
 * the values uniforms.js packs u.surface_offset and u.tile_extent from — so
 * the readout and the shader cannot disagree.
 */
export function cityFramePosition(position, cityOffsetM, tileExtentM) {
  if (!(tileExtentM > 0)) return null;
  const fold = (v, offset) => {
    const t = (v - offset) % tileExtentM;
    return t < 0 ? t + tileExtentM : t;
  };
  return [fold(position[0], cityOffsetM[0]),
          fold(position[1], cityOffsetM[1]),
          position[2]];
}

/**
 * Cyberpunk's opening view, in the loaded field's own relative frame.
 *
 * CITY_START_CAMERA is pinned in city metres because that is the frame the
 * view lives in — a street canyon is a place in the TILE, not a fraction of
 * whatever cloud box is flying over it. The conversion here places the
 * CLOUD frame: offset + city metres, made relative to this field's box. The
 * camera then derives its own surface frame from that world position
 * (FlightCamera._resyncSurface), which recovers positionCityM folded at the
 * tile — so both frames open on the street the capture named, whatever the
 * domain size.
 */
function cityStartCamera(bmin, bmax) {
  const [cx, cy, cz] = K.CITY_START_CAMERA.positionCityM;
  const world = [K.CITY_TILE_OFFSET_M[0] + cx, K.CITY_TILE_OFFSET_M[1] + cy, cz];
  return {
    position: worldToRelative(world, bmin, bmax),
    azimuth: K.CITY_START_CAMERA.azimuth,
    elevation: K.CITY_START_CAMERA.elevation,
    fov: K.CITY_START_CAMERA.fov,
  };
}

export class Scene {
  /**
   * `parts.store`: the outer level's extinction (fieldstore.js FieldStore),
   * the scene's from here on.
   *
   * `parts.zLevels`: the heights (m) of the outer level's levels, ascending,
   * with bmin.z and bmax.z half a layer beyond the outermost (levels.js);
   * null where they are not known, and the levels are then taken as even
   * in the box. A nest (attachNest) carries its own.
   */
  constructor(device, parts) {
    this.device = device;
    this.zLevels = null;
    // The finer field in part of this one's box (attachNest), or null:
    // { texture, view, shape, bmin, bmax, zLevels, name }.
    this.nest = null;
    this._readers = new Set();
    Object.assign(this, parts);
    if (this.zLevels != null) {
      this.zLevels = checkBox(this.zLevels, this.bmin[2], this.bmax[2],
                              this.shape[2]);
    }
  }

  /** What the uniform block says of the surface the field stands on
   *  (uniforms.js packUniforms): the sea, or the night city. */
  surfaceState() {
    return {
      city: Boolean(this.city), cityOffsetM: this.cityOffsetM ?? [0.0, 0.0],
      oceanFifDx: this.oceanFifDx, oceanTileExtent: this.oceanTileExtent,
      surfacePeriodM: this.surfacePeriod, clockPeriodS: this.clockPeriod,
      oceanEnabled: true, oceanMaxLod: this.oceanMaxLod,
    };
  }

  /**
   * Where a world position is in the city, or null when this is not a city
   * scene. See cityFramePosition — the ocean scenes have no second frame and
   * must not grow a meaningless one.
   */
  cityPosition(position) {
    if (!this.city) return null;
    return cityFramePosition(position, this.cityOffsetM, this.oceanTileExtent);
  }

  get nested() { return this.nest !== null; }

  /** Whether the field has ice and rain, their shares read already or not. */
  get hasIce() { return Boolean(this.sharesSource?.ice); }
  get hasRain() { return Boolean(this.sharesSource?.rain); }

  /** Whether the shares of ice and rain are still to be read (viewer/ice.js
   *  readShares): what draws the field needs them first. */
  get sharesUnread() { return Boolean(this.sharesSource && !this.sharesTexture); }

  /**
   * What the field is made of but droplets, for the hosts (iceshare.js
   * ALL_DROPLETS). A getter, not a view kept beside its texture: the bind group
   * is rebuilt from the scene, and a view cached beside a texture that has since
   * been attached is a frame sampling the stand-in.
   */
  get shares() {
    return { view: this.sharesTexture?.createView() ?? null,
             ice: this.hasIce, rain: this.hasRain };
  }

  /** Why the ice fraction is not on offer, or null when it is. */
  get iceNote() {
    if (this.hasIce) return null;
    if (this.prebaked) {
      return "This demo has no ice data — its source field is liquid only, " +
             "so there is no phase split to show. The other demos have ice.";
    }
    // An upload that was OFFERED a second file and declined it gets a
    // different sentence from one that was never asked: the first has an
    // obvious remedy and saying "this file carries none" would be true and
    // useless. The offer is made at load and only at load, because the
    // extinction on screen already includes whatever ice there is — see
    // ingest/index.js.
    return this.iceSkipped
      ? "This field has no ice data. You were offered an ice file when it " +
        "loaded and continued without one — load the field again to attach " +
        "an ice file on the same grid."
      : "This field has no ice data — ice detection needs an ice mixing " +
        "ratio variable (QI / IWC) and this file carries none.";
  }

  /** Take ownership of the shares of ice and rain, lazily read. */
  attachShares(texture) {
    this.sharesTexture?.destroy();
    this.sharesTexture = texture;
  }

  /**
   * Attach a finer level. The nest ALWAYS tapers to zero at its own edges,
   * even in a periodic domain: that taper is how it blends out into the
   * coarse field around it.
   */
  attachNest(nest) {
    if (nest.zLevels != null) {
      nest = { ...nest, zLevels: checkBox(nest.zLevels, nest.bmin[2],
                                          nest.bmax[2], nest.shape[2]) };
    }
    const report = validateNestContainment(
      this.bmin, this.bmax, nest.bmin, nest.bmax,
      voxelSizes(this.shape, this.bmin, this.bmax));
    this.nest = { ...nest, view: nest.texture.createView() };
    return report;
  }

  /**
   * Take the nest off the scene and return it, null where there is none. Its
   * texture is the caller's to release, once nothing draws with it: the light
   * in hand is of the field with the nest, and draws until another is made.
   */
  detachNest() {
    const { nest } = this;
    this.nest = null;
    return nest;
  }

  /** How many times finer the nest is, by the two's spacings along x: levels
   *  are often the same in both. */
  nestFinerBy() {
    const along = ({ shape, bmin, bmax }) => voxelSizes(shape, bmin, bmax)[0];
    return along(this) / along(this.nest);
  }

  /** Fraction of the outer domain's volume the nest covers. */
  nestCoverageFraction() {
    if (!this.nest) return 0.0;
    let f = 1.0;
    for (let i = 0; i < 3; i++) {
      const span = this.bmax[i] - this.bmin[i];
      const overlap = Math.max(0.0,
        Math.min(this.bmax[i], this.nest.bmax[i]) -
        Math.max(this.bmin[i], this.nest.bmin[i]));
      f *= span > 0 ? overlap / span : 0.0;
    }
    return f;
  }

  /** `work`, a promise, goes on giving the graphics card jobs that read this
   *  scene's textures until it settles. Returns it. */
  readBy(work) {
    this._readers.add(work);
    const done = () => this._readers.delete(work);
    work.then(done, done);
    return work;
  }

  /** Settled when what reads the scene now has ended. */
  readersDone() { return Promise.allSettled([...this._readers]); }

  /** Give the textures back, once nothing reads them: what does is told to stop
   *  by whoever began it. */
  async release() {
    while (this._readers.size) await this.readersDone();
    this.store?.destroy();
    this.sharesTexture?.destroy();
    this.nest?.texture.destroy();
  }
}

/**
 * A demo's sun as flight should OPEN on it: the demo's own light, with a
 * near-horizon sun raised to K.MIN_START_SUN_ELEVATION.
 *
 * Upward only, and azimuth is never touched. A demo with no sun at all is
 * passed through as-is — the viewer has its own default for that, and
 * inventing one here would hide the absence.
 */
function startSun(sun) {
  if (!sun || !(sun.elevation < K.MIN_START_SUN_ELEVATION)) return sun;
  return { ...sun, elevation: K.MIN_START_SUN_ELEVATION };
}

/** The address of a demo's file. The schema is in it, so that a cache which
 *  still holds that name's file of an earlier format is not asked for it;
 *  meta.json itself is revalidated on every load. */
export const demoFile = (baseUrl, file) =>
  `${baseUrl}/${file}?v=${encodeURIComponent(K.DEMO_SCHEMA)}`;

/**
 * What createFieldStore needs of a demo stored as its bricks, from `volume`,
 * its meta.json's volume block: the atlas's size in bricks, and the index,
 * fetched. Null for a demo stored whole. Throws where the block is not one
 * this viewer's shader can read: a field read through the wrong index is a
 * scramble of cloud, and nothing after this would notice.
 */
async function demoPacking(baseUrl, volume) {
  const block = volume.bricks;
  if (!block) return null;
  const refuse = (why) => {
    throw new Error(`This demo's bricks cannot be read: ${why}. Remake it ` +
                    "with tools/prebake_demos.py.");
  };
  if (block.voxels !== BRICK_VOXELS) {
    refuse(`they are ${block.voxels} voxels a side, and this viewer reads ` +
           `${BRICK_VOXELS}`);
  }
  if (!block.atlas_shape_xyz.every((n) => n > 0 && n % BRICK_SIDE === 0)) {
    refuse(`their atlas is [${block.atlas_shape_xyz}], not a whole number ` +
           `of bricks of ${BRICK_SIDE}`);
  }
  const counts = brickCounts(volume.shape_xyz);
  if (String(block.index.shape_xyz) !== String(counts)) {
    refuse(`their index is [${block.index.shape_xyz}], and a field of ` +
           `[${volume.shape_xyz}] voxels has [${counts}]`);
  }
  if (block.index.format !== "r32uint") {
    refuse(`their index is stored as '${block.index.format}'`);
  }
  const bytes = await fetchBytes(demoFile(baseUrl, block.index.file), null, "gzip");
  if (bytes.length !== counts[0] * counts[1] * counts[2] * 4) {
    refuse(`the file of their index holds ${bytes.length} bytes`);
  }
  const packing = { atlas: block.atlas_shape_xyz.map((n) => n / BRICK_SIDE),
                    index: new Uint32Array(bytes.buffer) };
  const wrong = checkIndex(packing.index, packing.atlas, block.count);
  if (wrong) refuse(wrong);
  return packing;
}

/**
 * Build the demo scene from the exported payload.
 * `progress(stage, fraction)` reports download and upload separately because
 * the download is the slow part on a first visit and the upload is the slow
 * part afterwards, and saying so is better than one bar that stalls.
 *
 * `surface` is a thunk rather than a URL for the same reason the file loader
 * takes one: the tiles are field-independent and belong to the session, so
 * loading the demo after a file (or the other way round) reuses the tile
 * already on the card instead of allocating a second one and abandoning it.
 * It takes the surface kind — "ocean", or "city" for the night city —
 * because which tile a demo stands on is the demo's call
 * (meta.surface)…
 *
 * …unless the PAGE overrides it. `surfaceKind` does that, for two callers:
 * cyberpunk mode, which flies the same demos every other mode does standing
 * them on the city (the alternative was a parallel set of city-surfaced
 * bakes, the same volumes twice on disk to carry one boolean), and
 * ?surface= (main.js), which stands a demo on the sea.
 */
export async function loadDemoScene(device, baseUrl, surface, progress,
                                    { surfaceKind: forcedSurface = null,
                                      onField = null } = {}) {
  progress?.("Downloading the cloud field…", 0);
  const meta = await (await fetch(`${baseUrl}/meta.json`,
                                  { cache: "no-cache" })).json();
  // One format is read. A demo of another could be drawn wrong without an
  // error: levels at the wrong heights, a share of ice in the wrong voxels.
  if (meta.schema !== K.DEMO_SCHEMA) {
    throw new Error(
      `${baseUrl}/meta.json is a demo of schema ${JSON.stringify(meta.schema)}; ` +
      `this soar reads ${K.DEMO_SCHEMA}. Make the demo again with ` +
      "tools/prebake_demos.py.");
  }
  const surfaceKind = forcedSurface ?? meta.surface;
  if (!["ocean", "city"].includes(surfaceKind)) {
    throw new Error(
      `The '${meta.id}' demo asks for surface '${surfaceKind}', which this ` +
      "viewer does not know. It knows 'ocean' and 'city'.");
  }
  const shape = meta.volume.shape_xyz;
  // Stored whole, or as its bricks that hold cloud: what the file says. It
  // was decided where the file was made, by the rule in fieldbricks.py.
  const packing = await demoPacking(baseUrl, meta.volume);
  const stored = meta.volume.bricks ?? meta.volume;

  // The texture is created BEFORE the download so the volume can stream
  // straight onto the card slab by slab (streamWholeVolume): the JS heap
  // never holds the inflated field, which for the multi-gigabyte demos is
  // the difference between loading and the browser running out of memory.
  // It also means a field too large for this GPU fails here, in one
  // sentence, before a single volume byte is downloaded.
  const store = await createFieldStore(
    device, shape, packing, "the demo cloud field");
  // From here the field exists on the card and nothing else holds it. Any
  // throw before the Scene takes ownership has to give it back.
  try {
    const { bmin, bmax, z_levels: zLevels } = meta.volume;
    const periodic = meta.periodic;
    // All of the field but its values: what draws it can be got ready.
    onField?.({ store, bmin, bmax, periodic, zLevels, city: surfaceKind === "city" });

    // The small files come beside the volume, not after it.
    const beside = Promise.all([
      fetchBytes(demoFile(baseUrl, "map.bin")), surface(surfaceKind)]);
    beside.catch(() => {});               // said where it is waited for

    // The volume ships gzipped. It is fp16 either way — the texture is
    // r16float — so this is purely wire size, and DecompressionStream means
    // a dumb static host works without any Content-Encoding negotiation.
    // The gzip file's trailer: what a lighting of this demo names the
    // field it was made for by (lightfile.js requireDemo).
    const volumeTap = gzipTrailerTap();
    try {
      await streamWholeVolume(
        device, store.texture,
        await fetchDecompressedStream(
          demoFile(baseUrl, stored.file),
          (f) => progress?.("Downloading the cloud field…", f * 0.9),
          "gzip", volumeTap.stream),
        packing ? meta.volume.bricks.atlas_shape_xyz : shape);
    } catch (err) {
      // The browser's own message for a stream that dies is a bare
      // "Failed to fetch", which reads like a server problem. On a machine
      // with little free memory it usually is not one.
      const gb = store.bytes / 2 ** 30;
      const wrapped = new Error(
        `Downloading '${meta.id}' failed midway: ` +
        `${String(err && err.message || err)}`);
      // An error that already knows what to advise (a refused writeTexture,
      // see streamWholeVolume) keeps its own; the memory guess below is for
      // the bare "Failed to fetch" that knows nothing.
      wrapped.advice = err?.advice ||
        `This field is ${gb.toFixed(1)} GB unpacked. If the connection is ` +
        "fine, the machine likely ran short of memory — a coarse variant " +
        "of the same field is in the list, or retry after closing other " +
        "tabs.";
      throw wrapped;
    }

    progress?.(surfaceKind === "city" ? "Raising the city…"
               : "Loading the ocean surface…", 0.95);
    const [mapBytes, surfaceTile] = await beside;

    const scene = new Scene(device, {
      store,
      shape,
      bmin, bmax,
      zLevels,
      oceanView: surfaceTile.view,
      oceanFifDx: surfaceTile.dx,
      oceanTileExtent: surfaceTile.tileExtent,
      surfacePeriod: surfaceTile.surfacePeriod,
      clockPeriod: surfaceTile.clockPeriod,
      oceanMaxLod: surfaceTile.maxLod,
      city: surfaceKind === "city",
      // The city tile's per-block cascade, for the minimap to draw the city
      // with. Null for an ocean scene, and null is what makes the minimap
      // build the cloud map instead — see Minimap's constructor.
      cityCells: surfaceTile.cells,
      // The demo's own offset when the demo asked for a city; the mode's when
      // the mode did, because a borrowed demo has no opinion about where a
      // city it never expected should sit under it.
      cityOffsetM: meta.city?.offset_m ?? (
        forcedSurface === "city" ? K.CITY_TILE_OFFSET_M : [0.0, 0.0]),
      albedo: new Float32Array(
        mapBytes.buffer, mapBytes.byteOffset, mapBytes.byteLength / 4),
      albedoShape: meta.map.shape_yx,
      // From the bake, because it is a property of the field rather than a
      // preference: TWP-ICE is a 102 km crop out of a larger run, and
      // wrapping it repeats a squall line.
      periodicDefault: periodic,
      title: meta.title,
      description: meta.description,
      sourceName: meta.source,
      // The ice's own file, where the source keeps it apart (TWP-ICE,
      // DALES): a render from that source needs both named.
      iceFrom: meta.ice && meta.ice.source !== meta.source
        ? { filename: meta.ice.source, iceVar: meta.ice.variable } : null,
      // The block average this demo was baked with from that file, present
      // only on a coarsened bake (marine-congestus-coarse: 2): the source
      // named above is the FINE field, so a reproduction command has to say
      // how the shipped grid was made from it (`--coarsen`), or the terminal
      // renders a different field in a different box.
      coarsen: meta.coarsen ?? null,
      // A bake is extinction and nothing else: the liquid and ice mixing
      // ratios went into it and cannot be taken back out. Said here rather
      // than inferred from an absent variable name, because the ice-detection
      // mode has to tell the two cases apart to explain either.
      prebaked: true,
      // …which is why the shares of ice and rain ship as their OWN files when
      // the source had them. What it takes to fetch them, not the shares
      // themselves. `kind` is what tells the viewer which loader to hand this
      // to — a demo needs no NetCDF reader, and pulling h5wasm in to tint a
      // baked field would be the download all over again. Absent `ice` block
      // means the source carried no ice variable (DYCOMS), and the menu then
      // says so (iceNote).
      sharesSource: demoShares(meta, baseUrl),
      // Under a forced city the demo's sun is a daylight sun and the
      // scene's light is a moon, so the mode's moon replaces it. A demo that
      // asked for the city itself carries a moon in this field already.
      //
      // Otherwise the demo's own sun, with a low one raised to
      // MIN_START_SUN_ELEVATION for the first frame — see that constant. The
      // clamp is here rather than in the bake so it governs what the app
      // OPENS at while meta.json keeps saying what the still was lit by,
      // which is the honest split: the card and the file are the record of a
      // picture, and this is a choice about flying.
      sun: forcedSurface === "city" ? K.CITY_MOON : startSun(meta.sun),
      // Where the landing page's still was taken from, so flight can open
      // there — see Camera.applyStart and viewer boot. Under a forced city
      // the mode's own opening view replaces it, for the same reason the
      // mode's moon replaces the demo's sun: the demo's camera is a daylight
      // aerial over cloud tops, and cyberpunk is a street. The mode's view
      // is pinned in the city frame (see CITY_START_CAMERA) and converted to
      // THIS field's relative frame here, where the box is known.
      startCamera: forcedSurface === "city"
        ? cityStartCamera(bmin, bmax) : (meta.still?.camera ?? null),
      // What a lighting of this demo is checked against (lightfile.js
      // requireDemo): its meta.json and where it is, and the trailers of
      // the gzip files read so far (the ice's and rain's are added when read).
      demoMeta: meta,
      demoBase: baseUrl,
      demoTrailers: { volume: volumeTap.trailer(), ice: null, rain: null },
    });
    return scene;
  } catch (err) {
    store.destroy();
    throw err;
  }
}

/** What it takes to fetch a demo's shares of ice and rain (loadDemoShares), from
 *  its meta.json, or null where it has neither. */
function demoShares(meta, baseUrl) {
  if (!meta.ice && !meta.rain) return null;
  const part = (block) => block && {
    url: demoFile(baseUrl, block.file),
    // What the file holds: one value per voxelsPerValue^3 voxels of the volume
    // (cloudyview/ice_share.py). Checked when it is loaded.
    shape: block.shape_xyz, voxelsPerValue: block.voxels_per_value,
  };
  return { kind: "demo", shape: meta.volume.shape_xyz,
           ice: part(meta.ice ?? null), rain: part(meta.rain ?? null) };
}

/** The bytes of two streams side by side (iceshare.js pairShares), as one; `ice`
 *  null where there is only the rain. */
function pairedStream(ice, rain) {
  const readers = [ice, rain].map((stream) => stream?.getReader() ?? null);
  const held = readers.map(() => new Uint8Array(0));
  return new ReadableStream({
    async pull(controller) {
      const ended = await Promise.all(readers.map(async (reader, k) => {
        while (reader && !held[k].length) {
          const { done, value } = await reader.read();
          if (done) return true;
          held[k] = value;
        }
        return false;
      }));
      if (ended.some(Boolean)) {
        if (ended[1] && (ended[0] || !ice)) { controller.close(); return; }
        throw new Error("the ice's file and the rain's are not of one length");
      }
      const n = ice ? Math.min(held[0].length, held[1].length) : held[1].length;
      controller.enqueue(pairShares(ice && held[0].subarray(0, n),
                                    held[1].subarray(0, n)));
      held.forEach((bytes, k) => { held[k] = bytes.subarray(n); });
    },
  });
}

/**
 * Fetch a demo's prebaked shares of ice and rain and upload them.
 *
 * The demo counterpart of ingest's loadSharesVolume, and the same bargain: a
 * second volume, one value of each per 2 x 2 x 2 voxels of the field, paid for
 * only when it is wanted. `source` is the scene's `sharesSource` when its kind is
 * "demo". Returns the texture; the caller owns it from then on.
 *
 * No crop is negotiated and none is possible: the bake wrote these files from
 * the same arrays the extinction came out of, with the same window and flips.
 * `onTrailer(what, trailer)` hears each gzip file's trailer, as loadDemoScene
 * keeps the volume's.
 */
export async function loadDemoShares(device, source,
                                     { progress, onTrailer = null } = {}) {
  const parts = ["ice", "rain"].filter((what) => source[what]);
  // The shares are stored one value per block of voxels, and meta.json says the
  // block and the shape. A shape that is not the field's would tint it with
  // scrambled shares.
  for (const what of parts) {
    const { shape, voxelsPerValue: per } = source[what];
    const want = source.shape.map((n) => Math.ceil(n / per));
    if (String(shape) !== String(want)) {
      throw new Error(
        `This demo's ${what} is [${shape}], but one value per ${per} ` +
        `voxels of its [${source.shape}] volume is [${want}]. Remake it with ` +
        "tools/prebake_demos.py --shares-only.");
    }
  }
  const { shape } = source[parts[0]];
  const all = parts.join(" and ");
  const format = sharesFormat(Boolean(source.rain));
  progress?.(`Downloading the ${all}…`, 0);
  const texture = await createVolumeTexture(
    device, shape, `the demo's ${all}`, format);
  const taps = parts.map(() => (onTrailer ? gzipTrailerTap() : null));
  const done = parts.map(() => 0);
  try {
    const streams = await Promise.all(parts.map((what, k) =>
      fetchDecompressedStream(source[what].url, (f) => {
        done[k] = f;
        progress?.(`Downloading the ${all}…`,
                   0.9 * done.reduce((a, b) => a + b) / done.length);
      }, "gzip", taps[k]?.stream ?? null)));
    await streamWholeVolume(
      device, texture,
      source.rain ? pairedStream(source.ice ? streams[0] : null, streams.at(-1))
                  : streams[0],
      shape, (f) => progress?.(`Uploading the ${all}…`, 0.9 + 0.1 * f),
      VOLUME_TEXEL_BYTES[format]);
  } catch (err) {
    texture.destroy();
    throw err;
  }
  parts.forEach((what, k) => { if (taps[k]) onTrailer(what, taps[k].trailer()); });
  return texture;
}
