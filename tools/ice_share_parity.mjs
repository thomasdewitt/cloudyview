// Load the shares of ice and rain in a real Chrome by both of the app's ways, a dropped
// netCDF file (web/soar/ingest) and a demo's files (web/soar/scene.js
// loadDemoShares), and write back the bytes each texture holds on the
// GPU: the browser's half of tests/renderer/test_ice_share_browser.py.
//
//   node tools/ice_share_parity.mjs --web web --cdp 9333 \
//       --input in.json --output out.json
//
// in.json: { files: [{ name, data }], demos: [source], refused: [source] } with
// data base64, a `source` loadDemoShares's but for its parts' `data` in place of
// their urls, and `refused` sources it should throw on.
// out.json: { adapter, files: [{ zCrop, shape, data }], demos: [{ shape, data }],
// refused: [message or null], errors }; shapes are (x, y, z) and, with rain, 2;
// data z fastest but for that.
//
// Needs a Chrome started with --remote-debugging-port (tools/tint_check.mjs
// gives the command). Exit code 2: it could not run (no Chrome, a software
// adapter); 1: a load failed.

import { readFile, writeFile } from "node:fs/promises";
import { openTab, requireHardwareAdapter, serveTree } from "./soar_cdp.mjs";

function arg(name, fallback) {
  const i = process.argv.indexOf(`--${name}`);
  return i > 0 ? process.argv[i + 1] : fallback;
}

const PAGE = String.raw`
async (input) => {
  const b64 = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
  const toB64 = (u8) => {
    let s = "";
    for (let i = 0; i < u8.length; i += 0x8000) {
      s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
    }
    return btoa(s);
  };
  const SC = await import("/soar/scene.js");
  const K = await import("/soar/constants.js");
  const IN = await import("/soar/ingest/index.js");
  const { acquireAdapter, acquireDevice } = await import("/soar/gpu.js");
  const device = await acquireDevice(await acquireAdapter());
  const errors = [];
  device.addEventListener("uncapturederror", (e) => errors.push(e.error.message));

  const read = async (texture) => {
    const [nz, ny, nx] = [texture.width, texture.height, texture.depthOrArrayLayers];
    const channels = texture.format === "rg8unorm" ? 2 : 1, wide = nz * channels;
    const row = Math.ceil(wide / 256) * 256;
    const buffer = device.createBuffer({
      size: row * ny * nx, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow: row, rowsPerImage: ny },
                                [nz, ny, nx]);
    device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    const padded = new Uint8Array(buffer.getMappedRange());
    const out = new Uint8Array(wide * ny * nx);
    for (let i = 0; i < ny * nx; i++) {
      out.set(padded.subarray(i * row, i * row + wide), i * wide);
    }
    buffer.destroy();
    return { shape: [nx, ny, nz, ...(channels > 1 ? [channels] : [])], data: toB64(out) };
  };

  const ocean = await SC.loadOceanTile(device, "/soar/ocean", undefined,
                                       { schema: K.SURFACE_TILE_SCHEMAS.ocean });
  const files = [];
  for (const { name, data } of input.files) {
    const scene = await IN.loadFileScene(device, new File([b64(data)], name), {
      ocean: async () => ocean, progress: () => {},
      ask: async (q) => { throw new Error("the load asked about " + q.panel); } });
    files.push({ zCrop: scene.sharesSource.zCrop,
                 ...await read(await IN.loadSharesVolume(device, scene.sharesSource, {})) });
  }
  const load = (source) => SC.loadDemoShares(device, { ...source,
    ...Object.fromEntries(["ice", "rain"].map((what) => [what, source[what] && {
      ...source[what], url: URL.createObjectURL(new Blob([b64(source[what].data)])) }])) });
  const demos = [], refused = [];
  for (const source of input.demos) demos.push(await read(await load(source)));
  for (const source of input.refused) {
    refused.push(await load(source).then(() => null, (err) => err.message));
  }
  return { files, demos, refused, errors };
}`;

async function main() {
  const input = JSON.parse(await readFile(arg("input"), "utf8"));
  const server = await serveTree(arg("web", "web"));
  let tab;
  try {
    tab = await openTab(arg("cdp", "9333"));
    // WebGPU is only in a secure context: the served tree, not about:blank.
    await tab.goto(`${server.base}/`);
    const adapter = await requireHardwareAdapter(tab);
    const got = await tab.eval(`(${PAGE})(${JSON.stringify(input)})`);
    await writeFile(arg("output"), JSON.stringify({ adapter, ...got }));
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

await main();
