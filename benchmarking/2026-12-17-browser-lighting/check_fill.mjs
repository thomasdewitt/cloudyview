// witness's grid refill, checked in a real window (headed Chromium on port
// 9334), from a demo's opening view:
//   auto: auto quality on, W held FLY_S s: the tier, the grid in use, held,
//         waiting and filling every 0.25 s, and the frames a second; then
//         W let go: the time until the grid the tier asks for is in use,
//         and the fill's own numbers (LightMarcher fillSeconds, tauSeconds,
//         tauSlabs, evenSeconds).
//   hand: Low picked by hand and let fill parked; W held; after 3 s Medium
//         picked by hand: the fill's time in flight, and the frames a
//         second at Low before, at Medium during the fill, and after it.
//   node check_fill.mjs DEMO auto|hand OUT.json
// The window: Chromium started with --ozone-platform=x11 --enable-features=Vulkan
// --use-angle=vulkan --force-device-scale-factor=1 --window-size=1560,1000
// --remote-debugging-port=9334. The demos: the scratch set in
// temp/witness-demos (not in git), served at /soar/demos.
import { writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { openTab, requireHardwareAdapter, serveTree } from "../../tools/soar_cdp.mjs";

const REPO = fileURLToPath(new URL("../..", import.meta.url)).replace(/\/$/, "");
const [demo, mode, out] = process.argv.slice(2);
const FLY_S = Number(process.env.FLY_S ?? 25);
const sleep = (ms) => new Promise((ok) => setTimeout(ok, ms));

const server = await serveTree(`${REPO}/web`, { mounts: { "/soar/demos": `${REPO}/temp/witness-demos` } });
const tab = await openTab("9334");
const said = [];
const result = { demo, mode };
try {
  await tab.send("Runtime.enable");
  tab.onEvent((m) => {
    if (m.method === "Runtime.consoleAPICalled") {
      const text = m.params.args.map((a) => a.value ?? a.description ?? "").join(" ");
      if (/soar:/.test(text)) said.push(`${(performance.now() / 1000).toFixed(2)} ${text}`);
    }
  });
  await tab.goto(`${server.base}/`);
  result.adapter = await requireHardwareAdapter(tab);
  await tab.goto(`${server.base}/soar/`);
  await tab.eval(`localStorage.clear(); localStorage.setItem("soar.mode", "research");
    localStorage.setItem("soar.tutorialDone", "1"); localStorage.setItem("soar.tutorialResearchDone", "1"); true`);
  await tab.goto(`${server.base}/soar/?demo=${demo}`);
  await tab.waitFor(`(() => { const L = document.getElementById("loading");
    if (L.classList.contains("failed") && !L.hidden) throw new Error(L.innerText);
    return window.soar?.scene && L.hidden; })()`, 900000);
  // The page's helpers: a row of state, and the frames a second over a span.
  await tab.eval(`window.__row = (t0) => { const s = window.soar, r = s.renderer, w = r.witness, g = w.grid;
      return { t: +((performance.now() - t0) / 1000).toFixed(2), tier: r.qualityTier, inUse: g.divisor,
               held: r.witnessGridHeld, waiting: g.waiting, filling: g.wanted, frame: s.frameIndex,
               probe: !!s._probe }; };
    window.__fps = async (ms) => { const s = window.soar, f0 = s.frameIndex, t0 = performance.now();
      await new Promise((ok) => setTimeout(ok, ms));
      return (s.frameIndex - f0) / ((performance.now() - t0) / 1000); };
    window.__fill = () => { const m = window.soar.renderer.witness.marcher;
      return { fillSeconds: m.fillSeconds, tauSeconds: m.tauSeconds, tauSlabs: m.tauSlabs,
               evenSeconds: m.evenSeconds, divisor: m.tauDivisor }; };
    true`);
  await tab.eval(`(async () => { const s = window.soar; s.resume?.({ capture: false });
    await s.setRenderer("witness"); return true; })()`, 900000);
  await tab.waitFor(`window.soar.renderer.witnessActive`, 600000);
  if (mode === "auto") {
    result.rows = await tab.eval(`(async () => { const s = window.soar, t0 = performance.now(), rows = [];
      await new Promise((ok) => setTimeout(ok, 300));
      s.camera.keys.add("w"); s._wake("check");
      while (performance.now() - t0 < ${FLY_S * 1000}) {
        rows.push(window.__row(t0));
        await new Promise((ok) => setTimeout(ok, 250));
      }
      s.camera.keys.delete("w");
      const stopAt = performance.now();
      rows.push({ ...window.__row(t0), stop: true });
      while (performance.now() - stopAt < 60000) {
        const r = window.__row(t0); rows.push(r);
        if (!r.held && r.filling === null && r.waiting === null && performance.now() - stopAt > 500) break;
        await new Promise((ok) => setTimeout(ok, 100));
      }
      return { rows, stopToFilledS: (performance.now() - stopAt) / 1000 }; })()`, (FLY_S + 120) * 1000);
    result.fill = await tab.eval(`window.__fill()`);
  } else {
    result.hand = await tab.eval(`(async () => { const s = window.soar, w = () => s.renderer.witness;
      s.setQualityTier("low");
      await w().gridReady;
      await new Promise((ok) => setTimeout(ok, 1500));
      s.camera.keys.add("w"); s._wake("check");
      await new Promise((ok) => setTimeout(ok, 1000));
      const lowFps = await window.__fps(2000);
      const before = window.__fill();
      const f0 = s.frameIndex, t0 = performance.now();
      const cv = document.querySelector("canvas"), canvas = [cv.width, cv.height];
      s.setQualityTier("medium");
      const filling = w().gridFilling;
      await w().gridReady;
      const fillWall = (performance.now() - t0) / 1000;
      const duringFps = (s.frameIndex - f0) / fillWall;
      const mediumFps = await window.__fps(3000);
      s.camera.keys.delete("w");
      return { canvas, lowFps, filling, fillWall, duringFps, mediumFps, before, after: window.__fill(),
               tier: s.renderer.qualityTier, moving: s.renderer.cameraMoving }; })()`, 300000);
  }
  result.said = said;
  console.log(JSON.stringify(mode === "auto" ? { ...result, rows: undefined } : result, null, 1));
} finally {
  if (out) writeFileSync(out, JSON.stringify({ ...result, said }, null, 1));
  await tab.close(); server.close();
}
