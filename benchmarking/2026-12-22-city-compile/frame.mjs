// What a frame in flight over the night city costs in Chrome, at each tier, from
// where the flight opens: to hold two trees against each other.
//
//   node benchmarking/2026-12-22-city-compile/frame.mjs --cdp 9333 [--web DIR]
//        [--tiers high,medium,low,minimal] [--window 1920x1080] [--rounds 7]
//        [--name WORD] [--out FILE.jsonl]
//
// A frame is Renderer.drawFrame as the loop calls it, the camera moving a metre a
// frame, into a target of the window's size. Frames go down in runs of at least
// 60 ms with one wait at the end; a row's ms is the median run's, per frame.

import { appendFileSync } from "node:fs";
import { openTab, requireHardwareAdapter, serveTree } from "../../tools/soar_cdp.mjs";

const argv = process.argv.slice(2);
const option = (name, fallback) => {
  const i = argv.indexOf(name);
  return i < 0 ? fallback : argv[i + 1];
};
const [W, H] = option("--window", "1920x1080").split("x").map(Number);
const out = option("--out", null);
const name = option("--name", "");
const server = await serveTree(option("--web", "web"));
let tab = null;
const done = async (code) => { await tab?.close(); server.close(); process.exit(code); };
try {
  tab = await openTab(option("--cdp", "9333"));
  await tab.goto(`${server.base}/`);
  const adapter = await requireHardwareAdapter(tab);
  await tab.goto(`${server.base}/soar/`);
  await tab.eval(`localStorage.clear(); localStorage.setItem("soar.mode", "cyberpunk");
    localStorage.setItem("soar.tutorialDone", "1"); true`);
  await tab.goto(`${server.base}/soar/`);
  await tab.waitFor(`!document.getElementById("capability").innerText.startsWith("Checking")`);
  await tab.eval(`document.getElementById("fly-less").click(); true`);
  await tab.waitFor(`(() => { const L = document.getElementById("loading");
    if (L.classList.contains("failed") && !L.hidden) throw new Error(L.innerText);
    return window.soar?.scene && L.hidden
      && window.soar.renderer.litFor(window.soar._viewKwargs()); })()`, 180000);
  for (const tier of option("--tiers", "high,medium,low,minimal").split(",")) {
    const row = await tab.eval(`(async () => {
      const s = window.soar, R = s.renderer, d = s.device;
      s._capturing = true;                 // the live loop stays off
      s.setAutoExposure(false, { byHand: false });
      s.setQualityTier(${JSON.stringify(tier)});
      const target = d.createTexture({ size: [${W}, ${H}], format: s.canvasFormat,
                                       usage: GPUTextureUsage.RENDER_ATTACHMENT });
      const from = [...s.camera.position];
      let index = 0;
      R.resetAccumulation(); R.setCameraMoving(true);
      const run = async (n) => {
        const t = performance.now();
        for (let i = 0; i < n;) {
          s.camera.position[0] = from[0] + index % 100;
          const marched = await R.drawFrame(target.createView(), s.canvasFormat,
            [${W}, ${H}], { ...s._viewKwargs(), frameIndex: index++ },
            { deltaSeconds: 1 / 30, waitForPipeline: true });
          if (marched) i++; else await new Promise((ok) => setTimeout(ok, 16));
        }
        await d.queue.onSubmittedWorkDone();
        return (performance.now() - t) / n;
      };
      await run(10);
      const n = Math.max(2, Math.min(200, Math.ceil(60 / await run(4))));
      const ms = [];
      for (let k = 0; k < ${Number(option("--rounds", "7"))}; k++) ms.push(await run(n));
      ms.sort((a, b) => a - b);
      s.camera.position[0] = from[0];
      target.destroy();
      return { ms: ms[ms.length >> 1], least: ms[0], run: n, render: [R._targets.w, R._targets.h] };
    })()`, 200000);
    console.log(`${name} ${adapter} ${tier}: ${row.ms.toFixed(2)} ms ` +
                `(least ${row.least.toFixed(2)}, ${row.render.join("x")})`);
    if (out) appendFileSync(out, JSON.stringify({ name, adapter, tier, window: [W, H], ...row }) + "\n");
  }
  await done(0);
} catch (err) {
  console.error(`frame.mjs: ${err.message}`);
  await done(err.code ?? 2);
}
