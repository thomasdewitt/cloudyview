// Whether a file is one h5wasm can open, by its first bytes. Read by the
// worker that opens it, and by the viewer before a flight is given up for it.

"use strict";

import { T } from "./strings.js";

/**
 * Refuse a file that is not HDF5 before libhdf5 ever sees it.
 *
 * What h5wasm says when asked to open one is "error - name not defined!",
 * which is libhdf5 failing to find a root object in bytes that were never an
 * HDF5 file — a message with nothing in it for the person holding the file.
 * The first bytes tell for certain. netCDF-3 is "CDF\x01" (classic),
 * "CDF\x02" (64-bit offset) or "CDF\x05" (64-bit data). HDF5 has its
 * signature at the start, or behind a user block, which is 512 bytes or a
 * power of two times that.
 */
const HDF5_SIGNATURE = [0x89, 0x48, 0x44, 0x46, 0x0d, 0x0a, 0x1a, 0x0a];

async function startsHdf5(file, at) {
  const bytes = new Uint8Array(await file.slice(at, at + 8).arrayBuffer());
  return HDF5_SIGNATURE.every((byte, i) => bytes[i] === byte);
}

export async function assertHdf5(file) {
  const magic = new Uint8Array(await file.slice(0, 4).arrayBuffer());
  const isCdf = magic[0] === 0x43 && magic[1] === 0x44 && magic[2] === 0x46
             && (magic[3] === 0x01 || magic[3] === 0x02 || magic[3] === 0x05);
  if (!isCdf) {
    for (let at = 0; at + 8 <= file.size; at = at ? 2 * at : 512) {
      if (await startsHdf5(file, at)) return;
    }
  }
  const err = new Error(isCdf ? T.notNetcdf4(file.name) : T.notNetcdf(file.name));
  err.advice = T.notNetcdf4Advice;
  throw err;
}
