// What a frame in flight costs in Chrome at each of a list of looks: a tier
// with settings of its own put in place, over a demo's three views.
//
//   node benchmarking/2026-12-21-overnight/cost.mjs --cdp 9343 --demo dycoms \
//        --look "high|high|" --look "a|low|renderScale=0.25;lodDegrees=0.6" \
//        [--window 1920x1080] [--views opening,under,down30] [--rounds 3] \
//        [--web web] [--demos DIR] [--out FILE.jsonl] [--adapter WORD]
//
// A --look is name|tier|settings: renderScale and the march's own settings
// go into the tier's witness record, historyScale into the tier itself, before
// the tier is set as a click sets it. A frame is Renderer.drawFrame as the
// loop calls it, the camera moving a metre a frame, history and all, into a
// target of the window's size. Frames go down in runs of at least 40 ms with
// one wait at the end of a run, so a fast card is timed at work and not at its
// waits; a row's ms is the median run's, per frame. Waits for the lock are the
// caller's (flock).

import { appendFileSync, readFileSync } from "node:fs";
import { openTab, requireHardwareAdapter, serveTree } from "../../tools/soar_cdp.mjs";

const argv = process.argv.slice(2);
const option = (name, fallback) => {
  const i = argv.indexOf(name);
  return i < 0 ? fallback : argv[i + 1];
};
const looks = argv.flatMap((a, i) => (a === "--look" ? [argv[i + 1]] : [])).map((v) => {
  const [name, tier, sets = ""] = v.split("|");
  return { name, tier, sets: Object.fromEntries(sets.split(";").filter(Boolean).map((kv) => {
    const [k, x] = kv.split("=");
    return [k, isNaN(Number(x)) ? x : Number(x)];
  })) };
});
const demo = option("--demo", "dycoms");
const [W, H] = option("--window", "1920x1080").split("x").map(Number);
const kind = option("--renderer", "witness");   // or glimpse, by day
const views = option("--views", "opening,under,down30").split(",");
const rounds = Number(option("--rounds", "3"));
const out = option("--out", null);
const card = option("--adapter", "");   // a word the adapter's name must hold
const places = JSON.parse(readFileSync(
  "benchmarking/2026-12-17-browser-lighting/tier_views.json"))[demo]?.views;
if (!looks.length || !places) {
  console.error("cost.mjs: --look name|tier|sets, and a demo tier_views.json has");
  process.exit(2);
}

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
    localStorage.setItem("soar.mode", "research");
    localStorage.setItem("soar.tutorialDone", "1");
    localStorage.setItem("soar.tutorialResearchDone", "1"); true`);
  await tab.goto(`${server.base}/soar/?demo=${demo}&renderer=${kind}&tier=minimal`);
  await tab.waitFor(`(() => { const L = document.getElementById("loading");
    if (L.classList.contains("failed") && !L.hidden) throw new Error(L.innerText);
    return window.soar?.scene && L.hidden && window.soar.renderer.screen !== null
      && window.soar.renderer.rendererKind === ${JSON.stringify(kind)}; })()`, 600000);
  await tab.eval(`(async () => {
    const s = window.soar, R = s.renderer, d = s.device;
    s._capturing = true;
    s.setAutoExposure(false, { byHand: false });
    const K = await import("${server.base}/soar/constants.js");
    window.__lost = null;
    d.lost.then((info) => { window.__lost = info.reason + ": " + info.message; });
    const target = d.createTexture({ size: [${W}, ${H}], format: s.canvasFormat,
                                     usage: GPUTextureUsage.RENDER_ATTACHMENT });
    let index = 0;
    window.__cost = async (place, tier, sets) => {
      const preset = K.QUALITY_PRESETS[tier];
      const was = { ...preset };
      const { historyScale, ...march } = sets;
      for (const k of Object.keys(march)) {
        if (!(k in preset.witness)) throw new Error("a tier's witness has no " + k);
      }
      preset.witness = { ...preset.witness, ...march };
      if (historyScale !== undefined) preset.historyScale = historyScale;
      // What glimpse flies in place of those, with its coarse copies of the field.
      if (preset.farCopied) {
        preset.farCopied = { ...preset.farCopied, ...(historyScale !== undefined && { historyScale }),
                             witness: { ...preset.farCopied.witness, ...march } };
      }
      s.setQualityTier(tier === "minimal" ? "low" : "minimal");
      s.setQualityTier(tier);
      await R.screen.gridReady; await R.screen.seaReady; await R.screen.farReady;
      while ((R._pendingPipelines?.size ?? 0) > 0) await new Promise((ok) => setTimeout(ok, 20));
      const c = s.camera;
      R.resetAccumulation();
      R.setCameraMoving(true);
      let skipped = 0;
      const run = async (n) => {
        const t = performance.now();
        for (let i = 0; i < n;) {
          for (let a = 0; a < 3; a++) c.position[a] = place.position[a];
          c.position[0] += index % 100;
          c.azimuth = place.azimuth; c.elevation = place.elevation;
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
      Object.assign(preset, was);
      ms.sort((a, b) => a - b);
      return { ms: ms[ms.length >> 1], least: ms[0], run: n, skipped,
               render: [R._targets.w, R._targets.h], divisor: R.screen.tauDivisor };
    };
    return true; })()`);
  console.log(`# ${demo} on ${adapter}, ${W}x${H}`);
  // The first look once unread: a field near the size of the card's memory
  // is still being brought in.
  await tab.eval(`window.__cost(${JSON.stringify(places[views[0]])}, ` +
    `${JSON.stringify(looks[0].tier)}, ${JSON.stringify(looks[0].sets)})`, 600000);
  for (const view of views) for (const { name, tier, sets } of looks) {
    const row = await tab.eval(`window.__cost(${JSON.stringify(places[view])}, ` +
      `${JSON.stringify(tier)}, ${JSON.stringify(sets)})`, 600000);
    console.log(`${view.padEnd(8)} ${name.padEnd(14)} ${row.ms.toFixed(2).padStart(8)} ms ` +
                `(least ${row.least.toFixed(2)}, ${row.run} a run) ${row.render.join("x")}`);
    if (out) appendFileSync(out, JSON.stringify({ demo, adapter, window: [W, H], view, name, tier, sets, ...row }) + "\n");
  }
  await done(0);
} catch (err) {
  console.error(`cost: ${err.stack}`);
  await done(err.code ?? 2);
}
