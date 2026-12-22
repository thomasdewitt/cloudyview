// The sea's sky: the table of the light that comes down on the sea, which
// witness's march reads its reflection from (shader/lightmarch/seasky.wgsl,
// whose head says what is in it). One belongs to a LightMarcher, whose light
// it is filled from. The twin of cloudyview/soar/seasky.py.

"use strict";

import { closeAllocations, openAllocations, retireAfterSubmittedWork } from "./gpu.js";

// lm.sea_sky's values, by name (seasky.wgsl's LM_SEA_TRACED and on).
export const SEA_MODES = ["traced", "table", "guided"];
// The table: places a side, azimuths, rings from the horizon to straight up,
// and the rays a texel is the mean of; the angle the fill's steps are at
// least as long as, seen from the sea (degrees), its step near the sea and
// how far toward the sun it marches the optical depth itself (voxels); and
// where the table's plane lies in the field's height, from its floor. An open
// field's places go openMargin of its extent past each of its sides, where the
// sea reflects the field from beside it, or clear sky; there are openPlaces a
// side then.
export const SEA_SKY = Object.freeze({
  places: 48, azimuths: 32, rings: 16, rays: 4,
  lodDegrees: 1.5, stepVoxels: 4.0, nearVoxels: 0.0, plane: 0.15,
  openMargin: 0.5, openPlaces: 72,
});
// The one a page draws with until the full one is filled: an eighteenth of
// its rays, half a second of an integrated card's.
export const SEA_SKY_FIRST = Object.freeze({ ...SEA_SKY, places: 16, openPlaces: 24,
                                               rays: 2 });

/** How the places of a table of `settings` lie over a field that is
 *  `periodic` or open: { places: a side, margin: past each side }. */
export function seaSkyPlaces(settings, periodic) {
  return periodic ? { places: settings.places, margin: 0 }
                  : { places: settings.openPlaces, margin: settings.openMargin };
}

/** LmParams' members of a table, { settings, height, margin } (fillSeaSky's:
 *  its plane's height over the floor, m), for lm_meet_sea to use it by `mode`
 *  (SEA_MODES); without one (null) a facet's ray is traced by its own
 *  chances. */
export function seaSkyParams(mode, table) {
  if (!SEA_MODES.includes(mode)) {
    throw new Error(`the sea is one of ${SEA_MODES.join(", ")}; got ${mode}`);
  }
  if (table === null) return {};
  const { settings, height, margin } = table;
  return { sea_sky: SEA_MODES.indexOf(mode), sea_sky_azimuths: settings.azimuths,
           sea_sky_rays: settings.rays, sea_sky_height: height,
           sea_sky_margin: margin };
}

/** The plane's height over the floor (m) in a field from bmin to bmax. */
export function seaSkyHeight(settings, bmin, bmax, floorZ) {
  return bmin[2] - floorZ + settings.plane * (bmax[2] - bmin[2]);
}

/**
 * Fill a table of `settings` from `marcher`'s light, in slabs of its z sized
 * by `nextPlanes` (lightmarch.js tauSlabPlanes' arguments but for the slab's
 * own numbers: { slabS, planS }), and resolve to { tex, settings, height,
 * margin, seconds, slabs, destroy }. Its parameters and counts are its own,
 * and the marcher's grids are bound afresh for every slab, so the marcher may
 * draw, and fill another grid, meanwhile. onSlab() after each slab; what it throws
 * ends the fill, and its memory is given back.
 */
export async function fillSeaSky(marcher, settings, { nextPlanes, onSlab = null }) {
  const m = marcher;
  const f = m.field;
  const d = m.device;
  const slices = settings.rings * (settings.azimuths + 1);
  const { places, margin } = seaSkyPlaces(settings, f.periodic);
  const size = [places, places, slices];
  const height = seaSkyHeight(settings, f.bmin, f.bmax, f.sceneState().oceanZ);
  openAllocations(d);
  const tex = d.createTexture({
    label: "witness-sea-sky", size, dimension: "3d", format: "rgba16float",
    usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING |
           GPUTextureUsage.COPY_SRC });
  const paramsBuf = d.createBuffer({
    label: "sea-sky-params", size: m.paramsBuf.size,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const cappedBuf = d.createBuffer({
    label: "sea-sky-capped", size: m.cappedBuf.size,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
  await closeAllocations(d, "the sea's sky", size[0] * size[1] * size[2] * 8,
                         [tex, paramsBuf, cappedBuf]);
  const t0 = performance.now();
  let slabs = 0;
  try {
    const side = Math.ceil(places / 4);
    let planes = 1;
    let z0 = 0;
    let roundStart = t0;
    while (z0 < slices) {
      const n = Math.min(planes, slices - z0);
      const p = m.params([1, 1], {
        sub: 1, stepVoxels: settings.stepVoxels, nearVoxels: settings.nearVoxels,
        lodDegrees: settings.lodDegrees, sunDisc: false,
        seaSky: seaSkyParams("traced", { settings, height, margin }) });
      m.paramsLayout.write(p, { row_base: z0 });
      d.queue.writeBuffer(paramsBuf, 0, p);
      const enc = d.createCommandEncoder({ label: "lm_sea_sky_fill" });
      const cp = enc.beginComputePass();
      cp.setPipeline(m.seaSkyPipeline);
      cp.setBindGroup(0, f.sceneGroup(m.tauTex.createView(), m.uniformBuf));
      cp.setBindGroup(1, f.layouts.emptyGroup);
      cp.setBindGroup(2, d.createBindGroup({
        label: "lm_sea_sky_fill", layout: m.seaSkyLayout, entries: [
          ...m.marchEntries(paramsBuf, { cappedBuf }),
          { binding: 18, resource: tex.createView() }] }));
      cp.dispatchWorkgroups(side, side, n);
      cp.end();
      const ahead = d.queue.onSubmittedWorkDone().then(() => performance.now());
      d.queue.submit([enc.finish()]);
      const done = d.queue.onSubmittedWorkDone().then(() => performance.now());
      const [tAhead, tDone] = await Promise.all([ahead, done]);
      z0 += n;
      slabs += 1;
      planes = nextPlanes({ n, ownS: (tDone - tAhead) / 1000,
                            waitS: (tAhead - roundStart) / 1000, rest: slices - z0,
                            elapsedS: (tDone - t0) / 1000 });
      roundStart = tDone;
      onSlab?.();
    }
    await m.checkCapped("the sea's sky", { written: places ** 2 * slices,
                                           word: m.constructor.TEXELS_WORD,
                                           buffer: cappedBuf });
  } catch (err) {
    retireAfterSubmittedWork(d, tex);
    throw err;
  } finally {
    retireAfterSubmittedWork(d, paramsBuf, cappedBuf);
  }
  return { tex, settings, height, margin, slabs, seconds: (performance.now() - t0) / 1000,
           destroy: () => retireAfterSubmittedWork(d, tex) };
}
