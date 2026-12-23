// Make the quick light (web/soar/quicklight.js) of fields given as data in a
// real Chrome, draw it with witness's march, and write both back: the
// browser's half of tests/renderer/test_quicklight_browser.py, which does the
// same with the Python hosts and compares.
//
//   node tools/quicklight_parity.mjs --web web --cdp 9333 \
//       --input cases.json --output lights.json
//
// cases.json: { phase: { meta, data }, cases: [ { label, periodic, shape,
// bmin, bmax, zLevels, sigma, shares, windSpeed, asks, view } ] }, the
// field as tools/witness_parity.mjs takes it. `asks` is a list of { sunAzimuth,
// sunElevation, hazeDry, margin, directions }: the first light is made with the
// marcher, the next each beside the one before (LightMarcher.beside), as the app
// does when the sun or the haze is moved: under the same sun with the same grid
// of the depth toward it. Every one is drawn in `view` (packUniforms' view, its
// sun the light's).
// lights.json: { adapter, results: { label: [ { params, flux, grid, j,
// profile, seaDown, radiance, jobs, seconds } ] }, errors }.
//
// Needs a Chrome started with --remote-debugging-port (tools/tint_check.mjs
// gives the command). Exit code 2: it could not run (no Chrome, a software
// adapter); 1: a case failed.

import { readFile, writeFile } from "node:fs/promises";
import { openTab, requireHardwareAdapter, serveTree } from "./soar_cdp.mjs";

function arg(name, fallback) {
  const i = process.argv.indexOf(`--${name}`);
  return i > 0 ? process.argv[i + 1] : fallback;
}

const PAGE = String.raw`
async (input) => {
  const b64 = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
  const toB64 = (a) => {
    const u8 = new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
    let s = "";
    for (let i = 0; i < u8.length; i += 0x8000) {
      s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
    }
    return btoa(s);
  };
  const LB = await import("/soar/lightbake.js");
  const LM = await import("/soar/lightmarch.js");
  const QL = await import("/soar/quicklight.js");
  const FS = await import("/soar/fieldstore.js");
  const SC = await import("/soar/scene.js");
  const K = await import("/soar/constants.js");
  const BH = await import("/soar/behold.js");
  const { ALL_DROPLETS, sharesFormat } = await import("/soar/iceshare.js");
  const { createVolumeTexture, writeVolumeSlab } = await import("/soar/volumetexture.js");
  // The shares of ice and rain, per block or per voxel (cloudyview/ice_share.py):
  // their own shape.
  const sharesOf = async (device, s) => {
    if (!s) return ALL_DROPLETS;
    const [ix, iy, iz] = s.shape, bytes = b64(s.data);
    const texture = await createVolumeTexture(device, [ix, iy, iz], "the shares",
                                              sharesFormat(s.rain));
    writeVolumeSlab(device, texture, s.rain ? new Uint16Array(bytes.buffer) : bytes,
                    [0, 0, 0], [iz, iy, ix]);
    return { view: texture.createView(), ice: s.ice, rain: s.rain, texture };
  };
  const { acquireAdapter, acquireDevice } = await import("/soar/gpu.js");
  const device = await acquireDevice(await acquireAdapter());
  const errors = [];
  device.addEventListener("uncapturederror", (e) => errors.push(e.error.message));
  // A 3D rgba16float texture's halves, row after row, without the padding.
  const halves = async (texture) => {
    const [w, h, n] = [texture.width, texture.height, texture.depthOrArrayLayers];
    const row = Math.ceil(w * 8 / 256) * 256;
    const buf = device.createBuffer({
      size: row * h * n, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = device.createCommandEncoder();
    enc.copyTextureToBuffer({ texture }, { buffer: buf, bytesPerRow: row, rowsPerImage: h },
                            [w, h, n]);
    device.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const padded = new Uint8Array(buf.getMappedRange());
    const out = new Uint8Array(w * 8 * h * n);
    for (let y = 0; y < h * n; y++) {
      out.set(padded.subarray(y * row, y * row + w * 8), y * w * 8);
    }
    buf.destroy();
    return out;
  };
  const sources = await LB.loadWitnessSources(new URL("/soar/shader/", location.href));
  const ocean = await SC.loadOceanTile(device, "/soar/ocean", null,
                                       { schema: K.SURFACE_TILE_SCHEMAS.ocean });
  const phase = { meta: input.phase.meta,
                  data: new Float32Array(b64(input.phase.data).buffer) };
  const results = {};
  for (const c of input.cases) {
    const store = await FS.storeField(
      device, c.shape, new Uint16Array(b64(c.sigma).buffer), c.label, { bricks: null });
    const shares = await sharesOf(device, c.shares);
    const field = new LB.FieldOnDevice(device, {
      store, bmin: c.bmin, bmax: c.bmax, periodic: c.periodic, zLevels: c.zLevels,
      shares });
    field.setSurface(ocean.view);
    const quick = await QL.QuickLight.create(field, sources);
    let march = null;
    const out = [];
    for (const { hazeDry, directions, ...ask } of c.asks) {
      const t0 = performance.now();
      const light = await quick.outline({ ...ask, phase, windSpeed: c.windSpeed,
        air: LB.witnessAir({ hazeDry, relativeHumidity: BH.DEFAULT_RELATIVE_HUMIDITY }) });
      const sameTau = march?.light.sunAzimuth === light.sunAzimuth &&
                      march.light.sunElevation === light.sunElevation;
      const next = march
        ? await march.beside(light, phase, { lit: false, sameTau, sharing: true })
        : await LM.LightMarcher.create(field, light, sources, phase,
                                       { majorantBuf: quick.majorantBuf, lit: false });
      const t1 = performance.now();
      const filled = await quick.fill(light, next, { sharing: march !== null, directions });
      const [flux, grid] = [await halves(filled.fluxTex), await halves(filled.gridTex)];
      const t2 = performance.now();
      await next.take(filled);
      march?.destroy({ field: false, tau: !sameTau });
      march = next;
      const seconds = { grid: (t1 - t0) / 1000, fill: filled.seconds,
                        take: (performance.now() - t2) / 1000 };
      const drawn = await march.render(
        { ...c.view, sunAzimuth: light.sunAzimuth, sunElevation: light.sunElevation },
        { windSpeed: c.windSpeed, seed: 1 });
      const dims = QL.volumeDims(field.shape, field.bmax.map((v, k) => v - field.bmin[k]));
      out.push({
        params: toB64(QL.quickParams(quick.layout, light, {
          dims, bmin: field.bmin, bmax: field.bmax, meta: phase.meta,
          shares, directions, tauLines: march.tauLines })),
        flux: toB64(flux), grid: toB64(grid), j: toB64(filled.j),
        profile: toB64(filled.profile), seaDown: filled.seaDown,
        radiance: toB64(drawn.radiance), jobs: filled.jobs, seconds });
    }
    results[c.label] = out;
    march.destroy();
    quick.destroy();
    field.destroy();
    store.destroy();
    shares.texture?.destroy();
  }
  ocean.texture.destroy();
  return { results, errors };
}`;

async function main() {
  const web = arg("web", "web");
  const cdp = arg("cdp", "9333");
  const input = JSON.parse(await readFile(arg("input"), "utf8"));
  const server = await serveTree(web);
  let tab;
  try {
    tab = await openTab(cdp);
    // WebGPU is only in a secure context: the served tree, not about:blank.
    await tab.goto(`${server.base}/`);
    const adapter = await requireHardwareAdapter(tab);
    const got = await tab.eval(`(${PAGE})(${JSON.stringify(input)})`);
    await writeFile(arg("output"), JSON.stringify({ adapter, ...got }));
    console.log(`${Object.keys(got.results).length} fields on ${adapter}; ` +
                `${got.errors.length} device errors`);
    if (got.errors.length) {
      console.error(got.errors.join("\n"));
      process.exitCode = 1;
    }
  } catch (err) {
    console.error(err.message);
    process.exitCode = err.code === 2 ? 2 : 1;
  } finally {
    await tab?.close();
    server.close();
  }
}

main();
