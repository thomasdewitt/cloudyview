// Run witness's bake and march in a real Chrome (web/soar/lightbake.js,
// web/soar/lightmarch.js) on fields given as data, and write back what they
// make: the browser's half of tests/renderer/test_witness_browser.py, which
// bakes and marches the same fields with the Python hosts and compares.
//
//   node tools/witness_parity.mjs --web web --cdp 9333 \
//       --input cases.json --output lights.json
//
// cases.json: { phase: { meta, data }, cases: [ { label, periodic, shape,
// bmin, bmax, zLevels, sigma, ice, bricks, nest, bake, views } ] }, with sigma the
// field's halves and shares the bytes of its kinds (or null), both base64 in (x, y, z)
// order, z fastest (the texture's (nz, ny, nx)), bricks whether the field is
// stored as its bricks (true or false; null for web/soar/fieldbricks.js's
// rule), nest the finer field inside ({ sigma, shape, bmin, bmax, zLevels }) or
// null, and phase.data the package's rows, base64. `bake` is LightBaker.bake's options but for air
// and phase, with hazeDry and relativeHumidity for the air (a windSpeed
// there lights the field over the sea); `views` is a list of { view, march }
// (packUniforms' view, and render's options: a windSpeed there draws the
// sea, and must be the bake's). The sea's wave tile is loaded from
// /soar/ocean as the app loads it. And
// lightFile, when given, a light file (cloudyview/soar/lightfile.py) of the
// same field, gzipped and base64, which is read (web/soar/lightfile.js),
// held to the light computed here, and drawn in the same views.
// lights.json: { adapter, results: { label: { ... } }, errors }. Each case's
// `bands` says, for each view, whether the march on screen drawn in bands
// (web/soar/bands.js) is the picture drawn whole.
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
  const LF = await import("/soar/lightfile.js");
  const BR = await import("/soar/bricks.js");
  const FS = await import("/soar/fieldstore.js");
  const BD = await import("/soar/bands.js");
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
  const sameBytes = (a, b) => {
    const x = new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
    const y = new Uint8Array(b.buffer, b.byteOffset, b.byteLength);
    return x.length === y.length && x.every((v, i) => v === y[i]);
  };
  // What the marcher holds: a change of grid that fails must leave all of it.
  const held = (march) => [march.tauTex, march.evenTex, march.tauDivisor];
  const same = (a, b) => a.every((x, n) => x === b[n]);
  const otherDivisor = (march) => (march.tauDivisor === 1 ? 2 : 1);

  // The grid changed to another divisor (setTauDivisor, the app's way) with
  // the first slab's job left out: what it threw, how many jobs the fill
  // had asked for by then, and whether the marcher kept what it had.
  async function fillWithASlabLeftOut(march) {
    const proto = GPUComputePassEncoder.prototype;
    const dispatch = proto.dispatchWorkgroups;
    const had = held(march);
    let jobs = 0;
    let threw = null;
    proto.dispatchWorkgroups = function (...groups) {
      jobs += 1;
      if (jobs !== 1) dispatch.apply(this, groups);
    };
    try {
      await march.setTauDivisor(otherDivisor(march));
    } catch (err) {
      threw = err.message;
    } finally {
      proto.dispatchWorkgroups = dispatch;
    }
    return { threw, jobs, kept: same(had, held(march)) };
  }

  // The even term's light again: the jobs it is made in, and with them left
  // out, what it threw.
  async function evenWithItsJobLeftOut(march) {
    const proto = GPUComputePassEncoder.prototype;
    const dispatch = proto.dispatchWorkgroups;
    let jobs = 0;
    proto.dispatchWorkgroups = function (...groups) {
      jobs += 1;
      dispatch.apply(this, groups);
    };
    try {
      (await march._evenLight(march.tauTex)).destroy();
    } finally {
      proto.dispatchWorkgroups = dispatch;
    }
    let threw = null;
    proto.dispatchWorkgroups = function () {};
    try {
      (await march._evenLight(march.tauTex)).destroy();
    } catch (err) {
      threw = err.message;
    } finally {
      proto.dispatchWorkgroups = dispatch;
    }
    return { threw, jobs };
  }

  // The grid changed to another divisor and cancelled (onProgress throwing,
  // as the app's Cancel does) once the even term's pass has begun: what was
  // thrown, and whether the marcher kept what it had.
  async function cancelDuringTheEvenPass(march) {
    const had = held(march);
    const even = march._evenLight;
    let inEven = false;
    let heard = 0;
    march._evenLight = function (...args) {
      inEven = true;
      return even.apply(this, args);
    };
    let threw = null;
    try {
      await march.setTauDivisor(otherDivisor(march), { onProgress: () => {
        if (!inEven) return;
        heard += 1;
        throw new Error("cancelled in the even pass");
      } });
    } catch (err) {
      threw = err.message;
    } finally {
      delete march._evenLight;
    }
    return { threw, heard, kept: same(had, held(march)) };
  }

  const draw = async (march, views) => {
    const out = [];
    for (const v of views) {
      const m = await march.render(v.view, v.march ?? {});
      out.push({ radiance: toB64(m.radiance), depth: toB64(m.depth),
                 params: toB64(m.params), uniforms: toB64(m.uniforms),
                 seconds: m.seconds });
    }
    return out;
  };
  const { acquireAdapter, acquireDevice } = await import("/soar/gpu.js");
  const device = await acquireDevice(await acquireAdapter());
  // A texture's texels, row after row, without the rows' padding.
  const texels = async (texture, w, h, bytes) => {
    const row = Math.ceil(w * bytes / 256) * 256;
    const buf = device.createBuffer({
      size: row * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = device.createCommandEncoder();
    enc.copyTextureToBuffer({ texture }, { buffer: buf, bytesPerRow: row }, [w, h]);
    device.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const padded = new Uint8Array(buf.getMappedRange());
    const out = new Uint8Array(w * bytes * h);
    for (let y = 0; y < h; y++) {
      out.set(padded.subarray(y * row, y * row + w * bytes), y * w * bytes);
    }
    buf.unmap();
    buf.destroy();
    return out;
  };
  // The march on screen (lm_screen, as a frame draws it: tone mapped, with
  // the motion guide) of each view, whole and in bands of so many pairs of
  // rows (bands.js), each band a submit of its own: whether the bands'
  // picture is the whole one's, byte for byte, in both targets.
  const BAND_PAIRS = [1, 3, 5];
  const inBands = async (march, views) => {
    const out = [];
    const formats = ["rgba16float", "rgba16float"];
    const pipeline = await march.screenPipeline({ toneMap: true, guide: true, formats });
    for (const v of views) {
      const opts = v.march ?? {};
      const [w, h] = v.view.outputSize;
      const sea = (opts.windSpeed ?? null) !== null;
      const [scene] = march.sceneFor(v.view, { sea });
      device.queue.writeBuffer(march.paramsBuf, 0, march.screenParams(
        w, { ...opts, fov: sea ? v.view.camera.fov : null }));
      const groups = [scene, march.field.layouts.emptyGroup,
                      march.screenGroup(march.paramsBuf)];
      const targets = formats.map((format) => device.createTexture({
        size: [w, h], format,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC }));
      const order = BD.pairOrder(h);
      const picture = async (pairs) => {
        for (let from = 0; from < order.length; from += pairs) {
          const enc = device.createCommandEncoder();
          LM.encodeScreen(enc, targets.map((target, k) => ({
            view: target.createView(), loadOp: from === 0 ? "clear" : "load",
            storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: k === 0 ? 1 : 0 } })),
            pipeline, groups, pairs >= order.length ? null
              : { width: w, runs: BD.bandRuns(
                    order, from, Math.min(pairs, order.length - from), h) });
          device.queue.submit([enc.finish()]);
        }
        return [await texels(targets[0], w, h, 8), await texels(targets[1], w, h, 8)];
      };
      const same = (a, b) => sameBytes(a[0], b[0]) && sameBytes(a[1], b[1]);
      const whole = await picture(order.length);
      const r = { size: [w, h], pairs: order.length,
                  // A picture of more than one value, drawn the same twice:
                  // without both the comparison says nothing.
                  values: new Set(new Uint16Array(whole[0].buffer)).size,
                  again: same(await picture(order.length), whole), bands: {} };
      for (const pairs of BAND_PAIRS) r.bands[pairs] = same(await picture(pairs), whole);
      for (const target of targets) target.destroy();
      out.push(r);
    }
    return out;
  };
  const errors = [];
  device.addEventListener("uncapturederror", (e) => errors.push(e.error.message));
  const sources = await LB.loadWitnessSources(new URL("/soar/shader/", location.href));
  const withSea = input.cases.some((c) => (c.bake?.windSpeed ?? null) !== null ||
    (c.views ?? []).some((v) => (v.march?.windSpeed ?? null) !== null));
  let ocean = null;
  if (withSea) {
    const SC = await import("/soar/scene.js");
    const K = await import("/soar/constants.js");
    ocean = await SC.loadOceanTile(device, "/soar/ocean", null,
                                   { schema: K.SURFACE_TILE_SCHEMAS.ocean });
  }
  const phase = { meta: input.phase.meta,
                  data: new Float32Array(b64(input.phase.data).buffer) };
  const out = {};
  for (const c of input.cases) {
    const store = await FS.storeField(
      device, c.shape, new Uint16Array(b64(c.sigma).buffer), c.label,
      { bricks: c.bricks });
    const shares = await sharesOf(device, c.shares);
    let nest = null;
    if (c.nest) {
      const { sigma, ...where } = c.nest;
      const whole = await FS.storeField(
        device, c.nest.shape, new Uint16Array(b64(sigma).buffer),
        c.label + ", nest", { bricks: false });
      nest = { ...where, view: whole.view };
    }
    const field = new LB.FieldOnDevice(device, {
      store, bmin: c.bmin, bmax: c.bmax, nest,
      periodic: c.periodic, zLevels: c.zLevels, shares });
    if (ocean) field.setSurface(ocean.view);
    const baker = await LB.LightBaker.create(field, sources);
    // The majorant grid again, each pass cut into submits of one workgroup
    // of 64 cells: the same grid however it is cut.
    const cut = await BR.BrickBuilder.create(
      device, sources.bricks, LB.fieldForm(field), field.layouts.scene);
    const cutBuf = cut.build(field.store, baker.cellVoxels, null,
                             { submitReads: 1, scene: field });
    const majorantsCut = new Float32Array(
      await baker._read(cutBuf, baker.cells * 4));
    cutBuf.destroy();
    const { hazeDry, relativeHumidity, ...bakeOpts } = c.bake;
    const progress = [];
    const light = await baker.bake({
      ...bakeOpts, air: LB.witnessAir({ hazeDry, relativeHumidity }), phase,
      onProgress: (p) => progress.push(p.photons) });
    const r = {
      params: toB64(light.params), uniforms: toB64(light.uniforms),
      majorants: toB64(await baker.majorants()),
      majorantsCut: toB64(majorantsCut),
      sun: toB64(light.sun), sunSe: toB64(light.sunSe),
      complete: toB64(light.complete),
      profile: toB64(light.profile), profileSe: toB64(light.profileSe),
      profileRadiance: toB64(light.profileRadiance),
      airGrid: toB64(light.airGrid), airGridSe: toB64(light.airGridSe),
      airGridDims: light.airGridDims, airGridCell: light.airGridCell,
      airGridLo: light.airGridLo, margin: light.margin, air: light.air,
      windSpeed: light.windSpeed,
      ice: light.ice, phase: light.phase, stats: light.stats,
      progress: { last: progress.at(-1), total: light.photons.sun,
                  rising: progress.every((v, i) => i === 0 || v >= progress[i - 1]) },
      views: [],
    };
    if (c.views?.length) {
      const here = LM.marchLightOf(light);
      r.floor = here.floor;
      const march = await LM.LightMarcher.create(
        field, here, sources, phase,
        { ...(c.marcher ?? {}), majorantBuf: baker.majorantBuf });
      r.tau = toB64(await march.readTau());
      r.hops = toB64(await march.readHops());
      r.views = await draw(march, c.views);
      // The screen has no march to the sun from every point.
      r.bands = await inBands(march, c.views.filter((v) => !v.march?.directTau));
      r.shortFill = await fillWithASlabLeftOut(march);
      r.shortEven = await evenWithItsJobLeftOut(march);
      r.evenCancel = await cancelDuringTheEvenPass(march);
      march.destroy();
      if (c.lightFile) {
        const raw = await new Response(new Blob([b64(c.lightFile)]).stream()
          .pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
        const read = LF.parseLight(new Uint8Array(raw));
        r.fileSame = Object.fromEntries(["flux", "j", "grid", "profile"]
          .map((k) => [k, sameBytes(here[k], read[k])]));
        r.fileFloor = read.floor;
        // The majorants built afresh, as for a light read in the app.
        const fromFile = await LM.LightMarcher.create(field, read, sources,
                                                      phase, c.marcher ?? {});
        r.fileViews = await draw(fromFile, c.views);
        fromFile.destroy();
      }
    }
    r.shortFold = null;
    // The bake again (last: a bake that ends part-way leaves the baker's
    // sums as they fell) with lb_fold's jobs left out, as a driver that ends
    // one part-way leaves it (the page is told the job is done): what it
    // threw.
    {
      const proto = GPUComputePassEncoder.prototype;
      const { setPipeline, dispatchWorkgroups } = proto;
      let folding = false;
      proto.setPipeline = function (p) {
        folding = p === baker.pipelines.lb_fold;
        return setPipeline.call(this, p);
      };
      proto.dispatchWorkgroups = function (...groups) {
        if (!folding) dispatchWorkgroups.apply(this, groups);
      };
      try {
        await baker.bake({
          ...bakeOpts, air: LB.witnessAir({ hazeDry, relativeHumidity }), phase });
      } catch (err) {
        r.shortFold = err.message;
      } finally {
        proto.setPipeline = setPipeline;
        proto.dispatchWorkgroups = dispatchWorkgroups;
      }
    }
    out[c.label] = r;
    baker.destroy();
    field.destroy();
    store.destroy();
    shares.texture?.destroy();
  }
  ocean?.texture.destroy();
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
