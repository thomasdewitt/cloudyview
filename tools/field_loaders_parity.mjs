// Load cloud fields in a real Chrome by both of the app's ways, a dropped
// netCDF file (web/soar/ingest) and a demo's files (web/soar/scene.js
// loadDemoScene), and write back what each scene's field holds on the GPU:
// the browser's half of tests/renderer/test_field_loaders_browser.py.
//
//   node tools/field_loaders_parity.mjs --web web --cdp 9333 \
//       --input in.json --output out.json
//
// in.json: { files: [{ name, data }], demos: [{ name: data }] }, data base64;
// a demo is its directory, with the meta.json in it. A nested file's two
// groups are both loaded.
// out.json: { adapter, files: [field], demos: [field or { refused }],
// errors }; a field is { shape, bricks, row, texture: { shape, data },
// index: { shape, data }, zCrop, nest, trailer }, shapes (x, y, z), data z
// fastest.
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

  // The index's bytes are the CPU copy's: its texture cannot be copied from,
  // and test_witness_browser.py reads fields through it.
  const read = async (texture) => {
    const [nz, ny, nx] = [texture.width, texture.height, texture.depthOrArrayLayers];
    const row = Math.ceil(nz * 2 / 256) * 256;
    const buffer = device.createBuffer({
      size: row * ny * nx, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow: row, rowsPerImage: ny },
                                [nz, ny, nx]);
    device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    const padded = new Uint8Array(buffer.getMappedRange());
    const out = new Uint8Array(nz * ny * nx * 2);
    for (let i = 0; i < ny * nx; i++) {
      out.set(padded.subarray(i * row, i * row + nz * 2), i * nz * 2);
    }
    buffer.destroy();
    return { shape: [nx, ny, nz], data: toB64(out) };
  };
  const field = async (scene) => {
    const s = scene.store, t = s.indexTexture;
    return {
      shape: s.shape, sceneShape: scene.shape, bricks: s.bricks, row: s.uniformRow,
      texture: await read(s.texture),
      index: s.index && {
        shape: [t.depthOrArrayLayers, t.height, t.width],
        data: toB64(new Uint8Array(s.index.buffer, s.index.byteOffset, s.index.byteLength)) },
      zCrop: scene.iceSource?.zCrop ?? null,
      nest: scene._nest && { shape: scene._nest.shape, ...{ texture: await read(scene._nest.texture) } },
      trailer: scene.demoTrailers?.volume ?? null,
    };
  };

  const tile = await SC.loadOceanTile(device, "/soar/ocean", undefined,
                                      { schema: K.SURFACE_TILE_SCHEMAS.ocean });
  const files = [];
  for (const f of input.files) {
    const scene = await IN.loadFileScene(device, new File([b64(f.data)], f.name), {
      ocean: async () => tile, progress: () => {},
      ask: async (q) => {
        if (q.panel === "groups" && q.pairs.length) return { pair: q.pairs[0] };
        if (q.panel === "variable" && q.role === "ice") return { variable: null };
        throw new Error("the load asked about " + q.panel); } });
    files.push(await field(scene));
    scene.destroy();
  }

  // A demo's directory, answered from the input.
  const wire = globalThis.fetch;
  const demos = [];
  for (const [i, demo] of input.demos.entries()) {
    const base = "/a-demo-of-the-test/" + i;
    globalThis.fetch = async (url, ...rest) => {
      const name = String(url).startsWith(base + "/") && String(url).slice(base.length + 1);
      if (!name) return wire(url, ...rest);
      if (!(name in demo)) return new Response(null, { status: 404 });
      const bytes = b64(demo[name]);
      return new Response(bytes, { headers: { "content-length": bytes.length } });
    };
    try {
      const scene = await SC.loadDemoScene(device, base, async () => tile, () => {});
      demos.push(await field(scene));
      scene.destroy();
    } catch (err) {
      demos.push({ refused: err.message });
    } finally {
      globalThis.fetch = wire;
    }
  }
  return { files, demos, errors };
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
