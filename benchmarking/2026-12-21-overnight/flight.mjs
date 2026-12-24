// What a flight's frame looks like against the picture it stands for: one
// scripted flight flown again for each of a list of settings, in one page
// load, and its last frames read back for flight.py to measure.
//
//   node benchmarking/2026-12-21-overnight/flight.mjs --cdp 9343 --demo congestus \
//        --out temp/flight/a --vary "now|medium|" --vary "short|medium|renderer.reproject.lifetimeS=0.1" \
//        [--renderer witness] [--fps 30] [--size 1280x720] [--crop X,Y,W,H] \
//        [--camera X,Y,Z,AZ,EL[,FOV]] [--sun AZ,EL] [--exposure E] \
//        [--speed M_PER_S] [--yaw DEG_PER_S] [--strafe] [--moving 30] [--keep 2] \
//        [--refs 128] [--time] [--web web] [--demos DIR]
//
// --sun is for Glimpse, which lights itself anew. --time prints each flight's
// time for a frame: the median of five runs of its last ten.
// A --look is the same with a tier's own settings (renderScale, the march's, and
// historyScale), put into the tier before it is set, as cost.mjs takes them.
// A --hold is a --look held and not flown: the top of that tier's hold ladder
// averaged as the reference is, written as one frame.
// A --vary is name|tier|settings, the settings "prop=value;..." on the viewer
// (window.soar), each put back after its flight. Every flight ends at the same
// camera with the same frame indices. ref.u8 is that view as High holds it,
// averaged over `refs` samples at full scale: one picture for all of them,
// since every tier of witness flies toward the same one. Written to --out:
// meta.json, ref.u8 and NAME.u8, the flight's last `keep` frames, RGBA.

import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { openTab, requireHardwareAdapter, serveTree } from "../../tools/soar_cdp.mjs";

const argv = process.argv.slice(2);
const option = (name, fallback) => {
  const i = argv.indexOf(name);
  return i < 0 ? fallback : argv[i + 1];
};
const nums = (s) => (s === null ? null : s.split(",").map(Number));
const out = option("--out", null);
const vary = argv.flatMap((a, i) =>
  (["--vary", "--look", "--hold"].includes(a) ? [[a, argv[i + 1]]] : [])).map(([a, v]) => {
  const [name, tier, sets = ""] = v.split("|");
  return { name, tier, sets, look: a !== "--vary", hold: a === "--hold" };
});
const demo = option("--demo", "congestus");
const kind = option("--renderer", "witness");
const [W, H] = option("--size", "1280x720").split("x").map(Number);
const crop = nums(option("--crop", null)) ?? [0, 0, W, H];
const camera = nums(option("--camera", null));
const sun = nums(option("--sun", null));
const exposure = option("--exposure", null);
const speed = option("--speed", null);
const yaw = Number(option("--yaw", "0"));
const strafe = argv.includes("--strafe");
const time = argv.includes("--time");
const fps = Number(option("--fps", "30"));
const moving = Number(option("--moving", "30"));
const keep = Number(option("--keep", "2"));
const refs = Number(option("--refs", "128"));
if (!out || !vary.length) { console.error("flight.mjs: --out DIR --vary name|tier|sets"); process.exit(2); }
mkdirSync(out, { recursive: true });

const demos = option("--demos", null);   // a demo set in place of the tree's own
const server = await serveTree(option("--web", "web"),
                               demos ? { mounts: { "/soar/demos": demos } } : {});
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
  await tab.goto(`${server.base}/soar/?demo=${demo}&renderer=${kind}&tier=high`);
  await tab.waitFor(`(() => { const L = document.getElementById("loading");
    if (L.classList.contains("failed") && !L.hidden) throw new Error(L.innerText);
    return window.soar?.scene && L.hidden
      && window.soar.renderer.rendererKind === ${JSON.stringify(kind)}; })()`, 600000);
  const meta = await tab.eval(`(async () => {
    const s = window.soar, R = s.renderer;
    const cap = await import("${server.base}/soar/capture.js");
    const K = await import("${server.base}/soar/constants.js");
    const camMod = await import("${server.base}/soar/camera.js");
    s._capturing = true;
    const W = ${W}, H = ${H}, dt = 1 / ${fps}, N = ${moving};
    s.setAutoExposure(false, { byHand: false });
    const sun = ${JSON.stringify(sun)}, exposure = ${JSON.stringify(exposure)};
    if (sun) s.setSun({ azimuth: sun[0], elevation: sun[1] });
    if (exposure !== null) s.exposure = Number(exposure);
    const cam = s.camera;
    const given = ${JSON.stringify(camera)};
    if (given?.length > 5) cam.fov = given[5];
    const end = given
      ? { pos: given.slice(0, 3), az: given[3], el: given[4] }
      : { pos: camMod.cameraWorldOrigin(cam.start.position, cam.bmin, cam.bmax),
          az: cam.start.azimuth, el: cam.start.elevation };
    const [fwd, right] = camMod.cameraBasis(end.az, 0);
    const way = ${strafe} ? right : fwd;
    const v = ${speed === null ? "cam.startSpeed" : Number(speed)};
    const target = cap.createOfflineTarget(s.device, [W, H], "flight");
    const readback = new cap.Readback(s.device, [W, H]);
    const [cx, cy, cw, ch] = ${JSON.stringify(crop)};
    const pose = (k) => {
      const t = (k - N) * dt;
      cam.position = [...end.pos];
      cam._resyncSurface();
      cam.displace(v * t * way[0], v * t * way[1], 0);
      cam.azimuth = (end.az + ${yaw} * t + 360) % 360;
      cam.elevation = end.el;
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
    const draw = (frameIndex) => R.drawFrame(
      target.view, target.format, [W, H], { ...s._viewKwargs(), frameIndex },
      { deltaSeconds: dt });
    const ready = async () => {
      if (R.witness) { await R.witness.gridReady; await R.witness.seaReady; }
      await R.screen?.farReady;
      while (R.compiling || !R.litFor(s._viewKwargs())) {
        await new Promise((ok) => setTimeout(ok, 20));
      }
    };
    const put = (sets) => {
      const back = [];
      for (const kv of sets.split(";").filter(Boolean)) {
        const [key, value] = kv.split("=");
        const parts = key.trim().split(".");
        let obj = s;
        for (const p of parts.slice(0, -1)) obj = obj[p];
        back.push([obj, parts.at(-1), obj[parts.at(-1)]]);
        obj[parts.at(-1)] = JSON.parse(value);
      }
      return () => { for (const [obj, p, was] of back) obj[p] = was; };
    };
    window.__flight = {
      look(tier, sets) {
        const preset = K.QUALITY_PRESETS[tier];
        const was = { ...preset };
        {
          preset.witness = { ...preset.witness };
          // What glimpse flies in place of those, with its coarse copies of the field.
          const far = preset.farCopied
            && (preset.farCopied = { ...preset.farCopied, witness: { ...preset.farCopied.witness } });
          for (const kv of sets.split(";").filter(Boolean)) {
            const [key, value] = kv.split("=");
            const to = isNaN(Number(value)) ? value : Number(value);
            if (key === "historyScale") for (const o of [preset, far]) { if (o) o.historyScale = to; }
            else if (key in preset.witness) for (const o of [preset, far]) { if (o) o.witness[key] = to; }
            else throw new Error("a tier's witness has no " + key);
          }
          s.setQualityTier("high");
        }
        s.setQualityTier(tier);
        return () => Object.assign(preset, was);
      },
      async fly(tier, sets, look) {
        if (!look) s.setQualityTier(tier);
        const undo = look ? this.look(tier, sets) : put(sets);
        await ready();
        R.resetAccumulation();
        R.setCameraMoving(true);
        const out = [];
        for (let k = 1; k <= N; k++) {
          pose(k);
          await draw(1000 + k);
          if (k > N - ${keep}) out.push(await grab());
          else if (k % 3 === 0) await s.device.queue.onSubmittedWorkDone();
        }
        const runs = [];
        for (let q = 0; q < ${time ? 5 : 0}; q++) {
          await s.device.queue.onSubmittedWorkDone();
          const from = performance.now();
          for (let k = N - 9; k <= N; k++) { pose(k); await draw(2000 + 10 * q + k); }
          await s.device.queue.onSubmittedWorkDone();
          runs.push((performance.now() - from) / 10);
        }
        const scale = R.renderScale;
        undo();
        return { scale, out, ms: runs.sort((a, b) => a - b)[2] ?? null };
      },
      async ref(n, tier = "high", sets = null) {
        const undo = sets === null ? () => {} : this.look(tier, sets);
        if (sets === null) s.setQualityTier(tier);
        await ready();
        pose(N);
        R.setCameraMoving(false);
        R._holdRung = R.holdRungCount - 1;
        R._applyRung();
        const on = R.reproject.on;
        R.reproject.on = false;
        R.resetAccumulation();
        for (let j = 0; j < n; j++) {
          await draw(50000 + j);
          if (j % 4 === 3) await s.device.queue.onSubmittedWorkDone();
        }
        const px = await grab();
        R.reproject.on = on;
        const scale = R.renderScale;
        undo();
        return { scale, out: [px] };
      },
      end() { readback.destroy(); target.texture.destroy(); s._capturing = false; },
    };
    return { end, speed: v, exposure: s.exposure, fov: cam.fov,
             sun: [s.sunAzimuth, s.sunElevation] };
  })()`);
  const flights = [];
  for (const { name, tier, sets, look, hold } of vary) {
    const got = await tab.eval(hold
      ? `window.__flight.ref(${refs}, ${JSON.stringify(tier)}, ${JSON.stringify(sets)})`
      : `window.__flight.fly(${JSON.stringify(tier)}, ${JSON.stringify(sets)}, ${look})`);
    writeFileSync(join(out, `${name}.u8`),
                  Buffer.concat(got.out.map((b) => Buffer.from(b, "base64"))));
    flights.push({ name, tier, sets, scale: got.scale, ms: got.ms });
    if (time) console.log(name, got.ms.toFixed(2), "ms");
  }
  writeFileSync(join(out, "ref.u8"),
                Buffer.from((await tab.eval(`window.__flight.ref(${refs})`)).out[0], "base64"));
  await tab.eval(`window.__flight.end(); true`);
  writeFileSync(join(out, "meta.json"), JSON.stringify({
    demo, kind, adapter, size: [W, H], crop, fps, moving, keep, refs, yaw, strafe,
    ...meta, flights }, null, 1));
  await done(0);
} catch (err) {
  console.error(`flight: ${err.stack}`);
  await done(err.code ?? 2);
}
