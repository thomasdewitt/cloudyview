// The 3D textures that hold a cloud field on the card, and the ways bytes get
// into them without passing a browser's or a machine's limits.

"use strict";

import { guardAllocation, volumeFits } from "./gpu.js";

// The two volume formats, and the bytes a texel of each costs. Extinction is
// r16float: it spans orders of magnitude and has no bounded range to quantize
// against. The ice fraction is r8unorm — a [0, 1] quantity read through a
// color ramp, where 1/255 steps are invisible and the halving is a whole
// field's worth of video memory, since the fraction sits BESIDE the
// extinction rather than replacing it. Both the demo bake
// (tools/prebake_demos.py) and the NetCDF ingest quantize the same way, so a
// field flown as a demo and the same field opened from disk agree.
export const VOLUME_TEXEL_BYTES = { r16float: 2, r8unorm: 1, rg8unorm: 2 };

// When a volume texture is made able to be a render target, which nothing
// ever draws to.
//
// The first write into a texture that does not cover the whole of it makes
// Chrome zero-fill the texture. Dawn's D3D12 backend (TextureD3D12.cpp,
// ClearTexture) does that by a render-target clear where the texture allows
// one, and otherwise by a copy from a staging buffer it allocates for the
// WHOLE texture at once: 256-aligned rows x height x depth, in one
// Dawn_DynamicUploaderStaging buffer (clearStagingBytes). The first 64 MB
// slab written into a 2048x2048x512 fp16 field therefore asked Windows for a
// 4294967296-byte buffer, twice D3D12's 2147483648 cap, and the upload died
// with "Buffer size exceeds the max buffer size limit" (reported on an RTX
// 5060, 2026-09-13; the same field loads on Metal). RENDER_ATTACHMENT on the
// texture selects the render-target clear, with no staging at all.
//
// It is not free. A texture made with it is slower to read, in Chrome over
// Vulkan, the one backend timed: on an RTX 5080 the atlas of congestus's
// bricks (714 texels a side) made witness's High 94.8 ms in a view across
// the field where it is 41.2 without the usage; on an integrated Radeon
// 610M whole frames were 1.2 to 1.9 times slower under witness and up to 5
// times under glimpse, a field stored whole (DYCOMS) the most
// (benchmarking/2026-12-18-witness-perf/results.md, "The brick atlas is
// slow to sample in Chrome"). So the usage is asked for
// only where the staging buffer would be large: over this many bytes, under
// D3D12's cap with a quarter of it to spare. Below it a texture is made as
// every one was before the fix, when fields under the cap loaded on Windows.
//
// The line is where it is for utah-convection, the heaviest demo, whose
// atlas stages 1.46 GB: at 1 GiB it alone would keep the usage and its cost.
//
// NOT RUN ON WINDOWS since this line was drawn (2026-12-20), and no bricked
// Utah has ever been loaded there without the usage: before the site ships,
// load utah-convection once in Chrome on a Windows machine and look for the
// upload dying, the tab lost, or a stall of many seconds (docs/deploy.md,
// "Before this ships"). If it fails, 1 GiB here puts the usage back on Utah
// alone. Whether D3D12 or Metal has the reading cost at all is not known.
export const VOLUME_CLEAR_STAGING_MAX_BYTES = 1.5 * 2 ** 30;

/** The bytes of the staging buffer Dawn's D3D12 backend zero-fills a volume
 *  texture of `shape` (nx, ny, nz) from, where it cannot clear it as a
 *  render target: rows of nz texels aligned to 256 bytes, ny of them a
 *  plane, nx planes. */
export function clearStagingBytes(shape, texelBytes) {
  const [nx, ny, nz] = shape;
  return Math.ceil(nz * texelBytes / 256) * 256 * ny * nx;
}

/** The usage of a volume texture of `shape`: read, written and copied from,
 *  and a render target only where its zero-fill would otherwise need a
 *  staging buffer over VOLUME_CLEAR_STAGING_MAX_BYTES. */
export function volumeTextureUsage(shape, texelBytes) {
  const usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST
              | GPUTextureUsage.COPY_SRC;
  return clearStagingBytes(shape, texelBytes) > VOLUME_CLEAR_STAGING_MAX_BYTES
    ? usage | GPUTextureUsage.RENDER_ATTACHMENT : usage;
}

/** A zero-initialized volume texture for an (nx, ny, nz) field: the field
 *  whole, the atlas of its bricks, or its ice share. */
export async function createVolumeTexture(device, shape, label,
                                          format = "r16float") {
  const texelBytes = VOLUME_TEXEL_BYTES[format];
  if (!texelBytes) {
    throw new Error(
      `createVolumeTexture does not know the format '${format}'; it knows ` +
      `${Object.keys(VOLUME_TEXEL_BYTES).join(" and ")}.`);
  }
  const fit = volumeFits(device.limits, shape, texelBytes);
  if (!fit.ok) {
    const err = new Error(fit.message);
    err.advice = fit.advice;
    throw err;
  }
  const [nx, ny, nz] = shape;
  return guardAllocation(device, label || "the cloud volume", fit.bytes, () =>
    device.createTexture({
      label: label || "soar-volume",
      size: [nz, ny, nx],           // width=nz, height=ny, depth=nx
      dimension: "3d",
      format,
      usage: volumeTextureUsage(shape, texelBytes),
    }));
}

/**
 * Write a slab of the field. `data` is laid out with z fastest, then y, then
 * x — the same order the texture wants, so this is a straight copy. The row
 * pitch comes from the view's own element size rather than a constant 2:
 * fp16 extinction arrives as a Uint16Array, the uint8 ice fraction as a
 * Uint8Array, and both go through here.
 * queue.writeTexture is used rather than a staging buffer on purpose: the
 * 256-byte bytesPerRow rule applies only to buffer-to-texture copies, and
 * nz*2 is almost never a multiple of 256.
 */
export function writeVolumeSlab(device, texture, data, origin, size) {
  device.queue.writeTexture(
    { texture, origin: { x: origin[0], y: origin[1], z: origin[2] } },
    data,
    { bytesPerRow: size[0] * data.BYTES_PER_ELEMENT,
      rowsPerImage: size[1] },
    size,
  );
}

// queue.writeTexture copies into driver-owned staging memory that is only
// reclaimed once the GPU has consumed it. Nothing in an upload loop submits
// work, so without a barrier every slab of a multi-gigabyte field piles up at
// once — which on a 3.5 GB field exhausts system memory and takes the device,
// and then the browser, down with it. Draining every this-many bytes bounds
// the pile to roughly one barrier's worth.
//
// It is also the chunk size for a whole-field upload below, which makes it do
// double duty: no single writeTexture call can then approach the 2 GB ceiling
// a browser puts on one source view.
export const UPLOAD_DRAIN_BYTES = 64 * 1024 * 1024;

/**
 * Upload a whole field straight off a byte stream, one slab at a time.
 *
 * NOT one writeTexture call. Firefox rejects a source view larger than 2 GB
 * outright ("ArrayBufferView ... larger than 2 GB"), which a 4.2 GB STEAM
 * field is. x is the texture's depth axis
 * (width=nz, height=ny, depth=nx), so a run of x planes is contiguous in
 * the source and needs no repacking.
 *
 * Inflating the entire gzipped volume into one JS ArrayBuffer and only then
 * uploading would hold, for a 4.15 GB field, 4.15 GB on top of the 4.15 GB
 * texture, which is more than an 8 GB machine has, and Chrome kills the
 * fetch mid-stream with a bare "Failed to fetch". Here the
 * JS heap never holds more than one UPLOAD_DRAIN_BYTES slab: the texture is
 * the only multi-gigabyte allocation, which is what lets a field of nearly
 * the machine's memory load at all.
 *
 * `stream` yields the DECOMPRESSED bytes, z fastest (the texture's own
 * layout, see writeVolumeSlab). `texelBytes` says which volume this is: 2
 * for the fp16 extinction field, 1 for the uint8 ice fraction beside it.
 * Throws if the stream ends short or runs long against `shape`.
 */
export async function streamWholeVolume(device, texture, stream, shape,
                                        onProgress, texelBytes = 2) {
  const [nx, ny, nz] = shape;
  const perPlaneBytes = ny * nz * texelBytes;     // one x plane
  const planes = Math.max(1, Math.floor(UPLOAD_DRAIN_BYTES / perPlaneBytes));
  const slab = new Uint8Array(planes * perPlaneBytes);
  let filled = 0;                                 // bytes waiting in `slab`
  let x0 = 0;                                     // next x plane to write

  const flush = async () => {
    const depth = filled / perPlaneBytes;         // integral by construction
    if (x0 + depth > nx) {
      throw new Error(
        `the volume stream carried more than the ${nx} x planes the ` +
        "metadata promised — wrong file behind the URL?");
    }
    // A writeTexture the browser refuses is reported asynchronously, as an
    // uncaptured validation error that main.js can only call "a bug in
    // cloudyview". Catch it here, where the field and the numbers are
    // known, and say what was being uploaded and how big it is.
    device.pushErrorScope("validation");
    writeVolumeSlab(
      device, texture,
      texelBytes === 2 ? new Uint16Array(slab.buffer, 0, filled / 2)
                       : new Uint8Array(slab.buffer, 0, filled),
      [0, 0, x0], [nz, ny, depth]);
    const refused = await device.popErrorScope();
    if (refused) {
      const gb = (nx * ny * nz * texelBytes) / 2 ** 30;
      const err = new Error(
        `The GPU refused the upload of x planes ${x0}-${x0 + depth - 1} ` +
        `(of ${nx}) into the ${nx}x${ny}x${nz} volume: ${refused.message}`);
      err.advice =
        `This volume is ${gb.toFixed(1)} GB on the card. The slab itself ` +
        `was ${(filled / 2 ** 20).toFixed(0)} MB, so the number the ` +
        "browser objects to is one it chose for the whole texture, not " +
        "something the page asked for. A coarser variant of the same " +
        "field is in the list.";
      throw err;
    }
    await device.queue.onSubmittedWorkDone();
    x0 += depth;
    filled = 0;
    onProgress?.(x0 / nx);
  };

  const reader = stream.getReader();
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      let off = 0;
      while (off < value.length) {
        const take = Math.min(value.length - off, slab.length - filled);
        slab.set(value.subarray(off, off + take), filled);
        filled += take;
        off += take;
        if (filled === slab.length) await flush();
      }
    }
  } finally {
    reader.releaseLock();
  }
  if (filled % perPlaneBytes !== 0) {
    throw new Error(
      `the volume stream ended mid-plane: ${filled % perPlaneBytes} stray ` +
      `bytes after ${x0} of ${nx} x planes — truncated download?`);
  }
  if (filled) await flush();
  if (x0 !== nx) {
    throw new Error(
      `the volume stream carried ${x0} x planes where the metadata ` +
      `promised ${nx} — truncated download?`);
  }
}
