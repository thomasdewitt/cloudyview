// Run web/soar/pathtracer.js in a real Chrome on scenes given as data, and
// write back the films it fills: the browser's half of
// tests/renderer/test_pathtrace_browser.py, which renders the same scenes
// with the Python host and compares.
//
//   node tools/pathtrace_parity.mjs --web web --cdp 9333 \
//       --input cases.json --output films.json
//
// cases.json: { phase: { meta, data }, cases: [ { label, periodic, shape,
// sigma, ice, bricks, zLevels, brick, sea, state, view, peakShare, trace } ] },
// with sigma the field's halves and shares the bytes of its kinds (or null), both
// base64 in (x, y, z) order, z fastest (the texture's (nz, ny, nx)), bricks
// whether the field is stored as its bricks (true or false; null for
// web/soar/fieldbricks.js's rule), and phase.data the package's rows, base64. `trace` is trace()'s options but
// for state and view; a hazeShare in it is { data: base64 halves, shape }.
// films.json: { adapter, results: { label: { film, uniforms, params, ... } } }.
//
// Needs a Chrome started with --remote-debugging-port (tools/tint_check.mjs
// gives the command). Exit code 2: it could not run (no Chrome, a software
// adapter); 1: a scene failed.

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
  const PT = await import("/soar/pathtracer.js");
  const FS = await import("/soar/fieldstore.js");
  const { acquireAdapter, acquireDevice } = await import("/soar/gpu.js");
  const { loadOceanTile } = await import("/soar/scene.js");
  const K = await import("/soar/constants.js");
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
  const device = await acquireDevice(await acquireAdapter());
  const errors = [];
  device.addEventListener("uncapturederror", (e) => errors.push(e.error.message));
  const sources = await PT.loadTracerSources(new URL("/soar/shader/", location.href));
  const pkg = { meta: input.phase.meta,
                data: new Float32Array(b64(input.phase.data).buffer) };
  let ocean = null;
  const out = {};
  for (const c of input.cases) {
    const store = await FS.storeField(
      device, c.shape, new Uint16Array(b64(c.sigma).buffer), c.label,
      { bricks: c.bricks });
    const tracer = await PT.PathTracer.create(
      device, sources, { periodic: c.periodic, unevenLevels: c.unevenLevels,
                         nested: c.nest !== null, fieldBricks: store.bricks });
    const shares = await sharesOf(device, c.shares);
    let nest = null;
    if (c.nest) {
      const { sigma, ...where } = c.nest;
      const whole = await FS.storeField(
        device, c.nest.shape, new Uint16Array(b64(sigma).buffer),
        c.label + ", nest", { bricks: false });
      nest = { ...where, view: whole.view };
    }
    tracer.setField({ store, zLevels: c.zLevels, shares, brick: c.brick, nest,
                      box: { bmin: c.state.bmin, bmax: c.state.bmax } });
    if (c.sea) {
      ocean ??= await loadOceanTile(device, new URL("/soar/ocean", location.href).href,
                                    null, { schema: K.SURFACE_TILE_SCHEMAS.ocean });
      tracer.setOcean(ocean.view);
    }
    tracer.setPhase(pkg, { peakShare: c.peakShare });
    const opts = { ...c.trace, state: c.state, view: c.view };
    if (opts.hazeShare) {
      opts.hazeShare = { shape: opts.hazeShare.shape,
                         data: new Uint16Array(b64(opts.hazeShare.data).buffer) };
    }
    let checkpoints = 0;
    let firstCheckpoint = null;
    const progress = [];
    opts.onProgress = (p) => progress.push(p.samples);
    if (c.checkpoints) {
      opts.onCheckpoint = (cp) => { checkpoints += 1; firstCheckpoint ??= cp; };
    }
    const r = await tracer.trace(c.spp, opts);
    const sameFilm = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
    let resumed = null;
    let stopped = null;
    if (c.checkpoints) {
      // Carried on from the first round's end: the same film.
      const again = await tracer.trace(c.spp, { ...opts, onCheckpoint: null,
                                                onProgress: null,
                                                resume: firstCheckpoint });
      resumed = { base: firstCheckpoint.base, same: sameFilm(again.film, r.film) };
      // Stopped once the first round has ended and the second begun: the
      // first round's end, and carried on from there, the same film. One
      // round a lane in each dispatch and one dispatch a batch, so the
      // second round spans many batches and the stop falls inside it.
      const ac = new AbortController();
      const half = await tracer.trace(c.spp, {
        ...opts, signal: ac.signal, onCheckpoint: null, steps: 1, budgetS: 1e-9,
        onProgress: (p) => { if (p.samples > firstCheckpoint.base * r.width * r.height) ac.abort(); } });
      const rest = half.checkpoint
        ? await tracer.trace(c.spp, { ...opts, onCheckpoint: null, onProgress: null,
                                      resume: half.checkpoint })
        : null;
      let refused = null;
      try {
        await tracer.trace(c.spp, { ...opts, seed: (opts.seed ?? 0) + 1,
                                    onCheckpoint: null, onProgress: null,
                                    resume: half.checkpoint });
      } catch (e) { refused = e.message; }
      // A checkpoint from before the squared luminance took three words:
      // 16 words a pixel and no pixelWords, refused by name, not misread.
      let refusedOld = null;
      try {
        const { pixelWords, ...old } = half.checkpoint;
        await tracer.trace(c.spp, { ...opts, onCheckpoint: null, onProgress: null,
                                    resume: { ...old, film: new Uint32Array(r.width * r.height * 16) } });
      } catch (e) { refusedOld = e.message; }
      stopped = { complete: half.complete, spp: half.spp,
                  dispatches: half.dispatches,
                  atCheckpoint: sameFilm(half.film, firstCheckpoint.film),
                  restSame: rest ? sameFilm(rest.film, r.film) : false,
                  refused, refusedOld };
    }
    out[c.label] = {
      film: toB64(new Uint8Array(r.film.buffer)),
      uniforms: toB64(new Uint8Array(r.uniforms.buffer, r.uniforms.byteOffset,
                                     r.uniforms.byteLength)),
      params: toB64(new Uint8Array(r.params.buffer)),
      majorants: toB64(new Uint8Array((await tracer.majorants()).buffer)),
      complete: r.complete, violations: r.violations, violation: r.violation,
      seconds: r.seconds, dispatches: r.dispatches, checkpoints,
      spp: r.spp, resumed, stopped,
      progress: { last: progress.at(-1), total: r.width * r.height * c.spp,
                  rising: progress.every((v, i) => i === 0 || v >= progress[i - 1]) },
    };
    tracer.destroy();
    store.destroy();
  }
  return { results: out, errors };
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
    console.log(`${Object.keys(got.results).length} scenes on ${adapter}; ` +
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
