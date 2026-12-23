// What a frame in flight over the night city costs in Chrome at each quality
// tier, over the demo's opening view and those of tools/night_city_harness.py.
//
//   node benchmarking/2026-12-23-one-march/city_cost.mjs --cdp 9343 \
//        [--demo congestus] [--tiers minimal,low,medium,high] \
//        [--window 1920x1080] [--rounds 3] [--web web] [--demos DIR] \
//        [--out FILE.jsonl] [--adapter WORD]
//
// A frame is Renderer.drawFrame as the loop calls it, the camera moving a metre
// a frame, history and all, into a target of the window's size. Frames go down
// in runs of at least 40 ms with one wait at the end of a run, so a fast card is
// timed at work and not at its waits; a row's ms is the median run's, per frame.
// `--web` times another checkout's app. Waits for the lock are the caller's
// (flock).

import { appendFileSync } from "node:fs";
import { openTab, requireHardwareAdapter, serveTree } from "../../tools/soar_cdp.mjs";

const argv = process.argv.slice(2);
const option = (name, fallback) => {
  const i = argv.indexOf(name);
  return i < 0 ? fallback : argv[i + 1];
};
const demo = option("--demo", "congestus");
const tiers = option("--tiers", "minimal,low,medium,high").split(",");
const [W, H] = option("--window", "1920x1080").split("x").map(Number);
const rounds = Number(option("--rounds", "3"));
const out = option("--out", null);
const card = option("--adapter", "");   // a word the adapter's name must hold
// Of the box: x and y as shares of it, z in metres.
const VIEWS = {
  opening: null,
  aerial: { at: [0.50, 0.50, 3300], azimuth: 45, elevation: -28 },
  base: { at: [0.35, 0.35, 900], azimuth: 30, elevation: -8 },
  street: { at: [0.60, 0.50, 60], azimuth: 265, elevation: 25 },
  horizon: { at: [0.80, 0.72, 1600], azimuth: 227, elevation: -4 },
};

const demos = option("--demos", null);   // a demo set in place of the tree's own
const server = await serveTree(option("--web", "web"),
                               demos ? { mounts: { "/soar/demos": demos } } : {});
let tab = null;
const done = async (code) => { await tab?.close(); server.close(); process.exit(code); };
try {
  tab = await openTab(option("--cdp", "9343"));
  await tab.send("Emulation.setDeviceMetricsOverride",
                 { width: 320, height: 180, deviceScaleFactor: 1, mobile: false });
  await tab.goto(`${server.base}/`);
  const adapter = await requireHardwareAdapter(tab);
  if (!adapter.includes(card)) throw new Error(`the card is ${adapter}, not ${card}`);
  await tab.goto(`${server.base}/soar/`);
  await tab.eval(`localStorage.clear();
    localStorage.setItem("soar.mode", "cyberpunk");
    localStorage.setItem("soar.tutorialDone", "1");
    localStorage.setItem("soar.tutorialResearchDone", "1"); true`);
  await tab.goto(`${server.base}/soar/?demo=${demo}&tier=minimal`);
  await tab.waitFor(`(() => { const L = document.getElementById("loading");
    if (L.classList.contains("failed") && !L.hidden) throw new Error(L.innerText);
    const s = window.soar;
    return s?.scene?.city && L.hidden && !s.renderer.compiling
      && s.renderer.litFor(s._viewKwargs()); })()`, 600000);
  await tab.eval(`(async () => {
    const s = window.soar, R = s.renderer, d = s.device;
    s._capturing = true;
    s.setAutoExposure(false, { byHand: false });
    const { bmin, bmax } = s.scene, c = s.camera;
    const opening = { position: [...c.position], azimuth: c.azimuth, elevation: c.elevation };
    window.__lost = null;
    d.lost.then((info) => { window.__lost = info.reason + ": " + info.message; });
    const target = d.createTexture({ size: [${W}, ${H}], format: s.canvasFormat,
                                     usage: GPUTextureUsage.RENDER_ATTACHMENT });
    let index = 0;
    window.__cost = async (view, tier) => {
      const place = view === null ? opening : { ...view, position: view.at.map(
        (v, a) => (a === 2 ? v : bmin[a] + v * (bmax[a] - bmin[a]))) };
      s.setQualityTier(tier === "minimal" ? "low" : "minimal");
      s.setQualityTier(tier);
      while (R.compiling || !R.litFor(s._viewKwargs())) await new Promise((ok) => setTimeout(ok, 20));
      R.resetAccumulation();
      R.setCameraMoving(true);
      let skipped = 0;
      const run = async (n) => {
        const t = performance.now();
        for (let i = 0; i < n;) {
          for (let a = 0; a < 3; a++) c.position[a] = place.position[a];
          c.position[0] += index % 100;
          c.azimuth = place.azimuth; c.elevation = place.elevation;
          c._resyncSurface();
          const marched = await R.drawFrame(target.createView(), s.canvasFormat,
            [${W}, ${H}], { ...s._viewKwargs(), frameIndex: index++ },
            { deltaSeconds: 1 / 30, waitForPipeline: false });
          if (window.__lost !== null) throw new Error("the device is lost: " + window.__lost);
          if (marched) i++;
          else { skipped++; await new Promise((ok) => setTimeout(ok, 16)); }
        }
        await d.queue.onSubmittedWorkDone();
        return (performance.now() - t) / n;
      };
      await run(2);
      const first = await run(2);
      const n = Math.max(1, Math.min(200, Math.ceil(40 / first)));
      const ms = [];
      for (let k = 0; k < ${rounds}; k++) ms.push(await run(n));
      ms.sort((a, b) => a - b);
      return { ms: ms[ms.length >> 1], least: ms[0], run: n, skipped,
               render: [R._targets.w, R._targets.h] };
    };
    return true; })()`);
  console.log(`# ${demo} over the city on ${adapter}, ${W}x${H}`);
  // The first once unread: a field near the size of the card's memory is still
  // being brought in.
  await tab.eval(`window.__cost(null, ${JSON.stringify(tiers[0])})`, 600000);
  for (const [name, view] of Object.entries(VIEWS)) for (const tier of tiers) {
    const row = await tab.eval(
      `window.__cost(${JSON.stringify(view)}, ${JSON.stringify(tier)})`, 600000);
    console.log(`${name.padEnd(8)} ${tier.padEnd(8)} ${row.ms.toFixed(2).padStart(8)} ms ` +
                `(least ${row.least.toFixed(2)}, ${row.run} a run) ${row.render.join("x")}`);
    if (out) appendFileSync(out, JSON.stringify({ demo, adapter, window: [W, H], view: name, tier, ...row }) + "\n");
  }
  await done(0);
} catch (err) {
  console.error(`city_cost: ${err.stack}`);
  await done(err.code ?? 2);
}
