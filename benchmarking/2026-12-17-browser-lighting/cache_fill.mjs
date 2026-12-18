// How long glimpse's cache of the depth toward the sun (soar-light-tau,
// Renderer.startLightBake / stepLightBake, 8 planes a frame) takes to fill
// in a real window (headed Chromium on port 9334), auto quality on, from a
// demo's opening view:
//   parked:  the sun set again where it is (setSun), the camera still;
//   flying:  the same with W held;
//   switch:  witness chosen and settled, the cache let go of as a switch
//            would, then G back to glimpse: from the switch until the cache
//            is read again (glimpse's probe comes first: the bake does not
//            step while a probe runs);
//   at once: finishLightBake (64 planes a step) and the queue's done, the
//            bake's own time with the frames held off.
//   node cache_fill.mjs DEMO OUT.json
// The window: Chromium started with --ozone-platform=x11 --enable-features=Vulkan
// --use-angle=vulkan --force-device-scale-factor=1 --window-size=1560,1000
// --remote-debugging-port=9334. The demos: the scratch set in
// temp/witness-demos (not in git), served at /soar/demos.
import { writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { openTab, requireHardwareAdapter, serveTree } from "../../tools/soar_cdp.mjs";

const REPO = fileURLToPath(new URL("../..", import.meta.url)).replace(/\/$/, "");
const [demo, out] = process.argv.slice(2);

const server = await serveTree(`${REPO}/web`, { mounts: { "/soar/demos": `${REPO}/temp/witness-demos` } });
const tab = await openTab("9334");
const result = { demo };
try {
  await tab.goto(`${server.base}/`);
  result.adapter = await requireHardwareAdapter(tab);
  await tab.goto(`${server.base}/soar/`);
  await tab.eval(`localStorage.clear(); localStorage.setItem("soar.mode", "research");
    localStorage.setItem("soar.tutorialDone", "1"); localStorage.setItem("soar.tutorialResearchDone", "1"); true`);
  await tab.goto(`${server.base}/soar/?demo=${demo}`);
  await tab.waitFor(`(() => { const L = document.getElementById("loading");
    if (L.classList.contains("failed") && !L.hidden) throw new Error(L.innerText);
    return window.soar?.scene && L.hidden; })()`, 900000);
  await tab.eval(`window.soar.resume?.({ capture: false }); true`);
  await tab.waitFor(`(() => { const s = window.soar; return !s._probe && !s._confirmTimer && s.renderer.lightCacheReady; })()`, 120000);
  // The page's helper: from now until the cache is read, in seconds and frames.
  await tab.eval(`window.__untilReady = async () => { const s = window.soar, r = s.renderer;
      const t0 = performance.now(), f0 = s.frameIndex;
      while (!r.lightCacheReady) await new Promise((ok) => setTimeout(ok, 5));
      return { seconds: (performance.now() - t0) / 1000, frames: s.frameIndex - f0, tier: r.qualityTier }; };
    true`);
  const canvas = await tab.eval(`(() => { const c = document.querySelector("canvas"); return [c.width, c.height]; })()`);
  result.canvas = canvas;
  result.tier = await tab.eval(`window.soar.renderer.qualityTier`);
  result.planes = await tab.eval(`window.soar.renderer._lightCacheDims`);
  const runs = (n, js) => Array.from({ length: n }, () => js);
  result.parked = [];
  for (const _ of runs(3)) {
    result.parked.push(await tab.eval(`(async () => { const s = window.soar;
      await new Promise((ok) => setTimeout(ok, 1000));
      s.setSun({ azimuth: s.sunAzimuth, elevation: s.sunElevation });
      return window.__untilReady(); })()`, 120000));
  }
  result.flying = [];
  for (const _ of runs(3)) {
    result.flying.push(await tab.eval(`(async () => { const s = window.soar, c = s.camera;
      c.reset(); c.keys.add("w"); s._wake("cache");
      await new Promise((ok) => setTimeout(ok, 1500));
      s.setSun({ azimuth: s.sunAzimuth, elevation: s.sunElevation });
      const r = await window.__untilReady();
      c.keys.delete("w"); return r; })()`, 120000));
  }
  result.atOnce = [];
  for (const _ of runs(3)) {
    result.atOnce.push(await tab.eval(`(async () => { const s = window.soar, r = s.renderer;
      await new Promise((ok) => setTimeout(ok, 1000));
      s._capturing = true;
      await r.device.queue.onSubmittedWorkDone();
      r.invalidateLightCache(); r.startLightBake(s._viewKwargs());
      const t0 = performance.now();
      await r.finishLightBake();
      await r.device.queue.onSubmittedWorkDone();
      const seconds = (performance.now() - t0) / 1000;
      s._capturing = false; s._wake("cache");
      return { seconds }; })()`, 120000));
  }
  result.switch = await tab.eval(`(async () => { const s = window.soar, r = s.renderer;
    await s.setRenderer("witness");
    const wait = async (f) => { while (!f()) await new Promise((ok) => setTimeout(ok, 20)); };
    await wait(() => r.witnessActive && !s._probe && !s._confirmTimer && !r.witnessGridHeld && !r.witness.gridFilling);
    await new Promise((ok) => setTimeout(ok, 1000));
    r.invalidateLightCache(); r.startLightBake(s._viewKwargs());
    const t0 = performance.now(), f0 = s.frameIndex;
    await s.setRenderer("glimpse");
    let probeEnd = null;
    while (!r.lightCacheReady) {
      if (probeEnd === null && !s._probe && !s._confirmTimer) probeEnd = (performance.now() - t0) / 1000;
      await new Promise((ok) => setTimeout(ok, 5));
    }
    return { seconds: (performance.now() - t0) / 1000, frames: s.frameIndex - f0,
             probeEndS: probeEnd, tier: r.qualityTier }; })()`, 300000);
  console.log(JSON.stringify(result, null, 1));
} finally {
  if (out) writeFileSync(out, JSON.stringify(result, null, 1));
  await tab.close(); server.close();
}
