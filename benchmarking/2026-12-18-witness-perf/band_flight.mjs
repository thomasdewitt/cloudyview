// Draw witness frames in a real Chrome as the live loop draws them, on a
// card slow enough that one march outlasts the driver, and say whether the
// device is still there.
//
//   node benchmarking/2026-12-18-witness-perf/band_flight.mjs \
//       --demos DIR --demo dycoms --cdp 9334 [--web web] [--tiers minimal,low,high] \
//       [--window 1920x1080] [--frames 4] [--still 640x360:2] [--out FILE.jsonl]
//       [--renderer glimpse] [--set lodDegrees=1.2] [--views under,down30]
//
// Each frame is Renderer.drawFrame with waitForPipeline false (the live
// loop's call: nothing waited for inside a frame) at the tier's render scale
// of --window, into an offscreen target, the app's own loop held off. The
// queue is waited for between frames, as a window's swap chain holds the
// loop to the card's pace; headless Chrome's own loop does not (see
// tools/witness_flight.mjs), and on a card this slow would bury it.
//
// A row a tier: the frames asked for and not drawn while the march's cost
// was searched for (web/soar/bands.js), the pixel cost it settled on, the
// submits a drawn frame made (its bands), each drawn frame's time, and
// whether the device was lost. --still SIZE:FRAMES then renders a witness
// still of so many samples through capture.js, the offline path.
// --renderer glimpse draws glimpse's frames the same way (the frame a
// visitor's card has to hold, whichever renderer), and --set gives witness
// settings in place of the tier's. --views flies the tiers again from each
// named view of benchmarking/2026-12-17-browser-lighting/tier_views.json
// (chrome_sample.mjs's), the camera put there and left; without it, the
// view the page opens on, a row's view "opening".
//
// What this cannot see is a job's own time; the kernel can
// (journalctl -k | grep 'ring gfx.*timeout').

import { readFileSync, appendFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const repo = join(here, "..", "..");
const { openTab, requireHardwareAdapter, serveTree } =
  await import(join(repo, "tools", "soar_cdp.mjs"));

const argv = process.argv.slice(2);
const option = (name, fallback) => {
  const i = argv.indexOf(name);
  return i < 0 ? fallback : argv[i + 1];
};
const webDir = option("--web", join(repo, "web"));
const demosDir = option("--demos", null);
const demo = option("--demo", null);
const cdpPort = option("--cdp", "9334");
const tiers = option("--tiers", "minimal,low,high").split(",");
const [W, H] = option("--window", "1920x1080").split("x").map(Number);
const frames = Number(option("--frames", "4"));
const still = option("--still", null);
const kind = option("--renderer", "witness");
const set = Object.fromEntries(option("--set", "").split(",").filter(Boolean)
  .map((item) => { const [k, v] = item.split("="); return [k, Number(v)]; }));
const out = option("--out", null);
const viewNames = option("--views", "").split(",").filter(Boolean);
const views = viewNames.length ? JSON.parse(readFileSync(join(repo,
  "benchmarking/2026-12-17-browser-lighting/tier_views.json")))[demo]?.views : null;
for (const name of viewNames) {
  if (!views?.[name]) {
    console.error(`tier_views.json has no view ${name} of ${demo}`);
    process.exit(2);
  }
}
if (!demosDir || !demo) {
  console.error("usage: band_flight.mjs --demos DIR --demo ID [--cdp 9334] " +
                "[--tiers ...] [--window WxH] [--frames N] [--still WxH:FRAMES]");
  process.exit(2);
}

const server = await serveTree(webDir, { mounts: { "/soar/demos": demosDir } });
let tab = null;
const done = async (code) => { await tab?.close(); server.close(); process.exit(code); };
const said = [];
const emit = (row) => {
  const line = JSON.stringify(row);
  console.log(line);
  if (out) appendFileSync(out, line + "\n");
};
try {
  tab = await openTab(cdpPort);
  await tab.send("Runtime.enable");
  tab.onEvent((m) => {
    if (m.method === "Runtime.consoleAPICalled" && m.params.type === "error") {
      said.push(m.params.args.map((a) => a.value ?? a.description ?? "").join(" "));
    } else if (m.method === "Runtime.exceptionThrown") {
      said.push(`exception: ${m.params.exceptionDetails?.exception?.description
                 ?? m.params.exceptionDetails?.text}`);
    }
  });
  // A small window: the app's own frames, before its loop is held off, are
  // then cheap.
  await tab.send("Emulation.setDeviceMetricsOverride",
                 { width: 320, height: 180, deviceScaleFactor: 1, mobile: false });
  await tab.goto(`${server.base}/`);
  const adapter = await requireHardwareAdapter(tab);
  console.log(`# adapter: ${adapter}`);
  await tab.goto(`${server.base}/soar/`);
  await tab.eval(`localStorage.clear();
    localStorage.setItem("soar.mode", "research");
    localStorage.setItem("soar.tutorialDone", "1");
    localStorage.setItem("soar.tutorialResearchDone", "1"); true`);
  await tab.goto(`${server.base}/soar/?demo=${demo}&renderer=${kind}&witnessFloor=sea`);
  await tab.waitFor(`(() => { const L = document.getElementById("loading");
    if (L.classList.contains("failed") && !L.hidden) throw new Error(L.innerText);
    return window.soar?.scene && L.hidden; })()`, 600000);
  await tab.waitFor(`(() => {
    if (${JSON.stringify(said)}.length) throw new Error("the page said an error");
    return window.soar.renderer.witnessActive === ${kind === "witness"}; })()`, 600000);
  // The app's loop off for good, and the queue's submits counted.
  await tab.eval(`(() => { const s = window.soar;
    s._capturing = true;
    const q = s.device.queue, submit = q.submit.bind(q);
    window.__submits = 0;
    q.submit = (buffers) => { window.__submits += 1; return submit(buffers); };
    window.__lost = null;
    s.device.lost.then((info) => { window.__lost = info.reason + ": " + info.message; });
    return true; })()`);
  for (const viewName of viewNames.length ? viewNames : [null]) for (const tier of tiers) {
    if (viewName) {
      const v = views[viewName];
      await tab.eval(`(() => { const c = window.soar.camera;
        c.position[0] = ${v.position[0]}; c.position[1] = ${v.position[1]};
        c.position[2] = ${v.position[2]};
        c.azimuth = ${v.azimuth}; c.elevation = ${v.elevation}; return true; })()`);
    }
    await tab.eval(`window.soar.setQualityTier(${JSON.stringify(tier)}); true`);
    await tab.waitFor(`(window.soar.renderer._pendingPipelines?.size ?? 0) === 0`, 300000);
    const row = await tab.eval(`(async () => {
      const s = window.soar, r = s.renderer, d = s.device;
      const K = await import("${server.base}/soar/constants.js");
      const witness = r.witnessActive ? r.witness : null;
      // --set: settings in place of the tier's, given as a tier's are.
      if (witness) witness.setSettings({ ...K.QUALITY_PRESETS[${JSON.stringify(tier)}].witness,
                                         ...${JSON.stringify(set)} });
      await witness?.gridReady;
      await d.queue.onSubmittedWorkDone();
      const size = [${W}, ${H}];
      const target = d.createTexture({ size, format: s.canvasFormat,
        usage: GPUTextureUsage.RENDER_ATTACHMENT });
      const view = () => s._viewKwargs();
      const drawn = [], submits = [];
      let asked = 0, skipped = 0;
      const t0 = performance.now();
      while (drawn.length < ${frames} && window.__lost === null) {
        const before = window.__submits;
        const t = performance.now();
        const marched = await r.drawFrame(target.createView(), s.canvasFormat, size,
          { ...view(), frameIndex: asked }, { deltaSeconds: 1 / 60, waitForPipeline: false });
        asked += 1;
        const made = window.__submits - before;
        await d.queue.onSubmittedWorkDone();
        if (marched) { drawn.push(performance.now() - t); submits.push(made); }
        else { skipped += 1; await new Promise((ok) => setTimeout(ok, 16)); }
        if (asked > 100000) throw new Error("no frame was ever drawn");
      }
      await new Promise((ok) => setTimeout(ok, 200));
      target.destroy();
      const c = r._witnessCost;
      return { tier: ${JSON.stringify(tier)}, render: [r._targets.w, r._targets.h],
               march: witness && { ...witness.settings },
               divisor: witness && witness.tauDivisor, set: ${JSON.stringify(set)},
               asked, skipped, frames_ms: drawn, submits,
               pixel_us: c ? c.perPixelS * 1e6 : null,
               seconds: (performance.now() - t0) / 1000, lost: window.__lost };
    })()`, 3600000);
    emit({ renderer: `${kind}-chrome`, pass: "band_flight", demo, window: [W, H],
           adapter, view: viewName ?? "opening", ...row });
    if (row.lost !== null) throw new Error(`the device is lost (${row.lost})`);
  }
  if (still) {
    const [size, n] = still.split(":");
    const [sw, sh] = size.split("x").map(Number);
    const row = await tab.eval(`(async () => {
      const s = window.soar;
      const cap = await import("${server.base}/soar/capture.js");
      const look = s._captureLook("high");
      const before = window.__submits;
      const t = performance.now();
      const img = await cap.renderStill(s.device, s.renderer,
        { ...s._captureViewKwargs(look), frameIndex: 0, sceneTime: 0.0 },
        [${sw}, ${sh}], look.preset, null, null,
        { frames: ${Number(n)}, witness: s.witnessStillSettings() });
      let sum = 0;
      for (let i = 0; i < img.data.length; i += 4) sum += img.data[i] + img.data[i + 1] + img.data[i + 2];
      await new Promise((ok) => setTimeout(ok, 200));
      return { size: [${sw}, ${sh}], samples: ${Number(n)},
               seconds: (performance.now() - t) / 1000,
               submits: window.__submits - before,
               mean: sum / (img.data.length / 4) / 3, lost: window.__lost };
    })()`, 3600000);
    emit({ renderer: "witness-chrome", pass: "band_still", demo, adapter, ...row });
    if (row.lost !== null) throw new Error(`the device is lost (${row.lost})`);
  }
  for (const line of said) console.log(`# page: ${line}`);
  await done(0);
} catch (err) {
  console.error(`band_flight: ${err.message}`);
  for (const line of said) console.error(`# page: ${line}`);
  await done(2);
}
