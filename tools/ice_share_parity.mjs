// Load the ice's share in a real Chrome by both of the app's ways, a dropped
// netCDF file (web/soar/ingest) and a demo's ice.bin.gz (web/soar/scene.js
// loadDemoIceVolume), and write back the bytes each texture holds on the
// GPU: the browser's half of tests/renderer/test_ice_share_browser.py.
//
//   node tools/ice_share_parity.mjs --web web --cdp 9333 \
//       --input in.json --output out.json
//
// in.json: { file: { name, data }, demo: { source, data }, refused: [source] }
// with data base64, `source` loadDemoIceVolume's but for its url, and
// `refused` sources it should throw on.
// out.json: { adapter, file: { zCrop, shape, data }, demo: { shape, data },
// refused: [message or null], errors }; shapes are (x, y, z), data z fastest.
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
    const row = Math.ceil(nz / 256) * 256;
    const buffer = device.createBuffer({
      size: row * ny * nx, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow: row, rowsPerImage: ny },
                                [nz, ny, nx]);
    device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    const padded = new Uint8Array(buffer.getMappedRange());
    const out = new Uint8Array(nz * ny * nx);
    for (let i = 0; i < ny * nx; i++) {
      out.set(padded.subarray(i * row, i * row + nz), i * nz);
    }
    buffer.destroy();
    return { shape: [nx, ny, nz], data: toB64(out) };
  };

  const ocean = await SC.loadOceanTile(device, "/soar/ocean", undefined,
                                       { schema: K.SURFACE_TILE_SCHEMAS.ocean });
  const file = new File([b64(input.file.data)], input.file.name);
  const scene = await IN.loadFileScene(device, file, {
    ocean: async () => ocean, progress: () => {},
    ask: async (q) => { throw new Error("the load asked about " + q.panel); } });
  const dropped = await IN.loadIceVolume(device, scene.iceSource, {});

  const url = URL.createObjectURL(new Blob([b64(input.demo.data)]));
  const demo = await SC.loadDemoIceVolume(device, { ...input.demo.source, url });
  const refused = [];
  for (const source of input.refused) {
    refused.push(await SC.loadDemoIceVolume(device, { ...source, url })
      .then(() => null, (err) => err.message));
  }
  return { file: { zCrop: scene.iceSource.zCrop, ...await read(dropped) },
           demo: await read(demo), refused, errors };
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
