// G from witness back to glimpse in a real window (headed Chromium on port
// 9334), now that witness lets glimpse's cache of the depth toward the sun
// go and glimpse makes it again at once (viewer/witnessing.js
// _showGlimpse): from the key to the cache made (the "Preparing…" wait),
// to glimpse's first frame, and to that frame done on the card; and the
// card's memory for the page under each. The demo opened with auto quality
// on, witness chosen, flown 6 s and stopped as alloc_demo.mjs does, then
// three round trips of G.
//   node glimpse_back.mjs DEMO OUT.json
// The window: Chromium started with --ozone-platform=x11 --enable-features=Vulkan
// --use-angle=vulkan --force-device-scale-factor=1 --window-size=1560,1000
// --remote-debugging-port=9334. The demos: the scratch set in
// temp/witness-demos (not in git), served at /soar/demos.
import { execFileSync } from "node:child_process";
import { writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { openTab, requireHardwareAdapter, serveTree } from "../../tools/soar_cdp.mjs";

const REPO = fileURLToPath(new URL("../..", import.meta.url)).replace(/\/$/, "");
const [demo, out] = process.argv.slice(2);
const sleep = (ms) => new Promise((ok) => setTimeout(ok, ms));
const cardMiB = () => Number(execFileSync("nvidia-smi",
  ["--query-gpu=memory.used", "--format=csv,noheader,nounits"], { encoding: "utf8" }).trim());

const SETTLED = `(() => { const s = window.soar, r = s.renderer;
  return !s._probe && !s._confirmTimer && !s._preparingGlimpse
    && (!r.witnessActive || (!r.witnessGridHeld && !r.witness.gridFilling))
    && (r.witnessActive || r.lightCacheReady); })()`;

const server = await serveTree(`${REPO}/web`, { mounts: { "/soar/demos": `${REPO}/temp/witness-demos` } });
const tab = await openTab("9334");
const result = { demo, trips: [] };
try {
  await tab.goto(`${server.base}/`);
  result.adapter = await requireHardwareAdapter(tab);
  await sleep(1000);
  result.baselineCardMiB = cardMiB();
  await tab.goto(`${server.base}/soar/`);
  await tab.eval(`localStorage.clear(); localStorage.setItem("soar.mode", "research");
    localStorage.setItem("soar.tutorialDone", "1"); localStorage.setItem("soar.tutorialResearchDone", "1"); true`);
  await tab.goto(`${server.base}/soar/?demo=${demo}`);
  await tab.waitFor(`(() => { const L = document.getElementById("loading");
    if (L.classList.contains("failed") && !L.hidden) throw new Error(L.innerText);
    return window.soar?.scene && L.hidden; })()`, 900000);
  await tab.eval(`(async () => { const s = window.soar; s.resume?.({ capture: false });
    await s.setRenderer("witness"); return true; })()`, 900000);
  await tab.waitFor(`window.soar.renderer.witnessActive`, 600000);
  await tab.waitFor(SETTLED, 120000);
  await tab.eval(`(async () => { const s = window.soar; s.camera.keys.add("w"); s._wake("back");
    await new Promise((ok) => setTimeout(ok, 6000)); s.camera.keys.delete("w"); return true; })()`, 60000);
  await sleep(1000);
  await tab.waitFor(SETTLED, 120000);
  result.canvas = await tab.eval(`(() => { const c = document.querySelector("canvas"); return [c.width, c.height]; })()`);
  result.planes = await tab.eval(`window.soar.renderer.scene.shape.map((n) => Math.ceil(n / 2))`);
  for (let i = 0; i < 3; i++) {
    await sleep(2000);
    const trip = {
      witness: { tier: await tab.eval(`window.soar.renderer.qualityTier`),
                 held: await tab.eval(`window.soar.renderer.lightCacheHeld`),
                 cardMiBForPage: cardMiB() - result.baselineCardMiB },
    };
    trip.back = await tab.eval(`(async () => { const s = window.soar, r = s.renderer;
      const t0 = performance.now();
      s.toggleRenderer();
      const f0 = s.frameIndex;
      let prepared = null;
      for (;;) {
        if (prepared === null && r.rendererKind === "glimpse") prepared = performance.now() - t0;
        if (r.rendererKind === "glimpse" && s.frameIndex > f0 && !s._preparingGlimpse) break;
        await new Promise((ok) => setTimeout(ok, 1));
      }
      const first = performance.now() - t0;
      await r.device.queue.onSubmittedWorkDone();
      const onCard = performance.now() - t0;
      return { preparedS: prepared / 1000, firstFrameS: first / 1000, onCardS: onCard / 1000,
               ready: r.lightCacheReady }; })()`, 120000);
    await tab.waitFor(SETTLED, 120000);
    await sleep(2000);
    trip.glimpse = { tier: await tab.eval(`window.soar.renderer.qualityTier`),
                     held: await tab.eval(`window.soar.renderer.lightCacheHeld`),
                     cardMiBForPage: cardMiB() - result.baselineCardMiB };
    await tab.eval(`(async () => { window.soar.toggleRenderer(); return true; })()`);
    await tab.waitFor(`window.soar.renderer.witnessActive`, 60000);
    await tab.waitFor(SETTLED, 120000);
    result.trips.push(trip);
    console.log(demo, JSON.stringify(trip));
  }
} finally {
  if (out) writeFileSync(out, JSON.stringify(result, null, 1));
  await tab.close(); server.close();
}
