// What a flight's stop does to the picture: a scripted flight through the
// browser's own renderer that stops dead, every frame about the stop read
// back and written out raw, for stop.py to measure.
//
//   node benchmarking/2026-12-21-overnight/stop.mjs --cdp 9343 --demo congestus \
//        --out temp/stop/a [--renderer witness] [--tier high] [--fps 30] \
//        [--size 1280x720] [--crop X,Y,W,H] [--camera X,Y,Z,AZ,EL] [--speed M_PER_S] \
//        [--moving 40] [--held 48] [--before 6] [--refs 256] [--web web] \
//        [--set "renderer.prop=value;..."] [--yaw DEG_PER_S]
//
// The live loop is held off (the viewer's capture flag) and drawFrame is
// called once a frame as the loop calls it. Written to --out: meta.json,
// frames.u8 (the frames, RGBA, one after another: `before` moving ones, then
// `held` parked ones), and ref.u8, the reference: the stopped view averaged
// in place over `refs` samples at the scale and sampling the hold ladder
// ended on. The exposure is held through the run.

import { mkdirSync, openSync, writeSync, closeSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { openTab, requireHardwareAdapter, serveTree } from "../../tools/soar_cdp.mjs";

const argv = process.argv.slice(2);
const option = (name, fallback) => {
  const i = argv.indexOf(name);
  return i < 0 ? fallback : argv[i + 1];
};
const nums = (s) => (s === null ? null : s.split(",").map(Number));
const out = option("--out", null);
const demo = option("--demo", "congestus");
const kind = option("--renderer", "witness");
const tier = option("--tier", "high");
const [W, H] = option("--size", "1280x720").split("x").map(Number);
const crop = nums(option("--crop", null)) ?? [0, 0, W, H];
const camera = nums(option("--camera", null));
const speed = option("--speed", null);
const yaw = Number(option("--yaw", "0"));
const fps = Number(option("--fps", "30"));
const moving = Number(option("--moving", "40"));
const held = Number(option("--held", "48"));
const before = Number(option("--before", "6"));
const refs = Number(option("--refs", "256"));
const sets = option("--set", "");
if (!out) { console.error("stop.mjs: --out DIR"); process.exit(2); }
mkdirSync(out, { recursive: true });

const server = await serveTree(option("--web", "web"));
let tab = null;
const done = async (code) => { await tab?.close(); server.close(); process.exit(code); };
try {
  tab = await openTab(option("--cdp", "9343"));
  await tab.goto(`${server.base}/`);
  const adapter = await requireHardwareAdapter(tab);
  await tab.goto(`${server.base}/soar/`);
  await tab.eval(`localStorage.clear();
    localStorage.setItem("soar.mode", "research");
    localStorage.setItem("soar.tutorialDone", "1");
    localStorage.setItem("soar.tutorialResearchDone", "1"); true`);
  await tab.goto(`${server.base}/soar/?demo=${demo}&renderer=${kind}&tier=${tier}`);
  await tab.waitFor(`(() => { const L = document.getElementById("loading");
    if (L.classList.contains("failed") && !L.hidden) throw new Error(L.innerText);
    return window.soar?.scene && L.hidden
      && window.soar.renderer.rendererKind === ${JSON.stringify(kind)}; })()`, 600000);
  const meta = await tab.eval(`(async () => {
    const s = window.soar, R = s.renderer;
    const cap = await import("${server.base}/soar/capture.js");
    const camMod = await import("${server.base}/soar/camera.js");
    s._capturing = true;
    const W = ${W}, H = ${H};
    const applySets = () => {
      for (const kv of ${JSON.stringify(sets)}.split(";").filter(Boolean)) {
        const [key, value] = kv.split("=");
        const parts = key.trim().split(".");
        let obj = s;
        for (const p of parts.slice(0, -1)) obj = obj[p];
        obj[parts.at(-1)] = JSON.parse(value);
      }
    };
    applySets();
    s.setQualityTier(${JSON.stringify(tier)});
    applySets();
    s.setAutoExposure(false, { byHand: false });
    await new Promise((ok) => setTimeout(ok, 50));
    if (R.witness) await R.witness.gridReady;
    while ((R._pendingPipelines?.size ?? 0) > 0 || (R.lightBakePending && !R.witnessActive)) {
      if (R.lightBakePending && !R.witnessActive) R.stepLightBake();
      await new Promise((ok) => setTimeout(ok, 20));
    }
    const cam = s.camera;
    const given = ${JSON.stringify(camera)};
    const start = given
      ? { pos: given.slice(0, 3), az: given[3], el: given[4] }
      : { pos: camMod.cameraWorldOrigin(cam.start.position, cam.bmin, cam.bmax),
          az: cam.start.azimuth, el: cam.start.elevation };
    const [fwd] = camMod.cameraBasis(start.az, 0);
    const v = ${speed === null ? "cam.startSpeed" : Number(speed)};
    const dt = 1 / ${fps}, N = ${moving};
    const target = cap.createOfflineTarget(s.device, [W, H], "stop");
    const readback = new cap.Readback(s.device, [W, H]);
    const [cx, cy, cw, ch] = ${JSON.stringify(crop)};
    const pose = (k) => {
      const t = Math.min(k, N) * dt;
      cam.position = [...start.pos];
      cam._resyncSurface();
      cam.displace(v * t * fwd[0], v * t * fwd[1], 0);
      cam.azimuth = (start.az + ${yaw} * t) % 360;
      cam.elevation = start.el;
    };
    const grab = async () => {
      const px = (await readback.read(target.texture)).data;
      const o = new Uint8Array(cw * ch * 4);
      for (let y = 0; y < ch; y++) {
        o.set(px.subarray(4 * ((cy + y) * W + cx), 4 * ((cy + y) * W + cx + cw)), 4 * y * cw);
      }
      let bin = "";
      for (let i = 0; i < o.length; i += 0x8000) {
        bin += String.fromCharCode(...o.subarray(i, i + 0x8000));
      }
      return btoa(bin);
    };
    const draw = async (k, frameIndex = k) => {
      // The first frames may still have pipelines and witness's cost to find.
      await R.drawFrame(target.view, target.format, [W, H],
                        { ...s._viewKwargs(), frameIndex }, { deltaSeconds: dt });
    };
    R.resetAccumulation();
    R.setCameraMoving(true);
    window.__stop = {
      async frame(k, read) {
        pose(k);
        R.setCameraMoving(k <= N);
        if (k > N) R.holdTick(5.0);
        await draw(1000 + k);
        return read ? await grab() : null;
      },
      async ref(n) {
        const on = R.reproject.on;
        R.reproject.on = false;
        R.resetAccumulation();
        for (let j = 0; j < n; j++) {
          await draw(0, 50000 + j);
          if (j % 4 === 3) await s.device.queue.onSubmittedWorkDone();
        }
        const px = await grab();
        R.reproject.on = on;
        return px;
      },
      state: () => ({ scale: R.renderScale, rung: R.holdRung,
                      accum: R.accumCount, spp: R.sppPerFrame }),
      end() { readback.destroy(); target.texture.destroy(); s._capturing = false; },
    };
    return { start, speed: v, bmin: cam.bmin, bmax: cam.bmax, exposure: s.exposure,
             fov: cam.fov, sun: [s.sunAzimuth, s.sunElevation] };
  })()`);
  const fd = openSync(join(out, "frames.u8"), "w");
  const states = [];
  for (let k = 1; k <= moving + held; k++) {
    const read = k > moving - before;
    const b64 = await tab.eval(`window.__stop.frame(${k}, ${read})`);
    if (read) {
      writeSync(fd, Buffer.from(b64, "base64"));
      states.push({ k: k - moving, ...await tab.eval(`window.__stop.state()`) });
    }
  }
  closeSync(fd);
  writeFileSync(join(out, "ref.u8"),
                Buffer.from(await tab.eval(`window.__stop.ref(${refs})`), "base64"));
  await tab.eval(`window.__stop.end(); true`);
  writeFileSync(join(out, "meta.json"), JSON.stringify({
    demo, kind, tier, adapter, size: [W, H], crop, fps, moving, held, before, refs, sets,
    yaw, ...meta, states }, null, 1));
  console.log(`${out}: ${demo} ${kind} ${tier}, start ${JSON.stringify(meta.start)}, ` +
              `speed ${meta.speed.toFixed(1)} m/s, exposure ${meta.exposure}, box ` +
              `${JSON.stringify(meta.bmin)} ${JSON.stringify(meta.bmax)}`);
  await done(0);
} catch (err) {
  console.error(`stop: ${err.stack}`);
  await done(err.code ?? 2);
}
