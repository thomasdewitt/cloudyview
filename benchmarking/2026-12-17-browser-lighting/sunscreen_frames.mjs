// glimpse's frame on the sun screen, where it draws in a haze as thick as
// the air chosen there (viewer/sunscreen.js sunScreenPreview), thinning
// with height on 1.5 km: timed with that height dependence on, as the
// screen draws it, and off, at the same haze. Height dependence was off by
// default for range: an upward ray in thinning haze is bounded only by the
// range ceiling (constants.js DEFAULT_HAZE_HEIGHT_DEPENDENT).
//
// The demo is opened with auto quality on, witness chosen (its ready-made
// lighting), and the sun screen opened as the menu's "Change the sun" does;
// the tier is the one auto left glimpse at there. Two views: the demo's
// opening, and 3 km up over the same point looking level along the same
// azimuth. A frame is drawFrame as the live loop calls it, into an offscreen
// target of the canvas's format, fenced on an idle queue: the median of
// SAMPLES after WARMUP, parked (camera still) and moving 3 m a frame.
//
//   node sunscreen_frames.mjs DEMO OUT.json [WxH]
//
// Needs a Chrome with --remote-debugging-port=9333 and the card to itself.
// The demos: the scratch set in temp/witness-demos (not in git).
import { writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { openTab, requireHardwareAdapter, serveTree } from "../../tools/soar_cdp.mjs";

const REPO = fileURLToPath(new URL("../..", import.meta.url)).replace(/\/$/, "");
const [demo, out, sizeArg] = process.argv.slice(2);
const [W, H] = (sizeArg ?? "1516x813").split("x").map(Number);
const WARMUP = 4, SAMPLES = 15;

const server = await serveTree(`${REPO}/web`, { mounts: { "/soar/demos": `${REPO}/temp/witness-demos` } });
const tab = await openTab("9333");
const result = { demo, size: [W, H], views: {} };
try {
  await tab.send("Emulation.setDeviceMetricsOverride", { width: W, height: H, deviceScaleFactor: 1, mobile: false });
  await tab.goto(`${server.base}/`);
  result.adapter = await requireHardwareAdapter(tab);
  await tab.goto(`${server.base}/soar/`);
  await tab.eval(`localStorage.clear(); localStorage.setItem("soar.mode", "research");
    localStorage.setItem("soar.tutorialDone", "1"); localStorage.setItem("soar.tutorialResearchDone", "1"); true`);
  await tab.goto(`${server.base}/soar/?demo=${demo}`);
  await tab.waitFor(`(() => { const L = document.getElementById("loading");
    if (L.classList.contains("failed") && !L.hidden) throw new Error(L.innerText);
    return window.soar?.scene && L.hidden; })()`, 900000);
  result.opening = await tab.eval(`(() => { const c = window.soar.camera;
    return { position: [...c.position], azimuth: c.azimuth, elevation: c.elevation, fov: c.fov }; })()`);
  await tab.eval(`(async () => { const s = window.soar; s.resume?.({ capture: false });
    await s.setRenderer("witness"); return true; })()`, 900000);
  await tab.waitFor(`window.soar.renderer.witnessActive && !window.soar._probe`, 600000);
  await tab.eval(`(() => { window.soar.openSunScreen(); return true; })()`);
  await tab.waitFor(`(() => { const s = window.soar;
    return s.sunScreen && !s.renderer.witnessActive && s.ui.panel === "witnessSun"
      && !s._preparingGlimpse && s.renderer.lightCacheReady && !s._probe; })()`, 120000);
  await new Promise((ok) => setTimeout(ok, 2000));
  result.screen = await tab.eval(`(() => { const s = window.soar, r = s.renderer;
    return { tier: r.qualityTier, renderScale: r.renderScale, hazeDry: s.sunScreen.hazeDry,
             preview: s.sunScreenPreview, flyer: { haze: s.haze, hazeHeightDependent: s.hazeHeightDependent } }; })()`);
  const o = result.opening;
  const views = {
    opening: o,
    up3kmLevel: { position: [o.position[0], o.position[1], 3000], azimuth: o.azimuth, elevation: 0, fov: o.fov },
  };
  for (const [name, v] of Object.entries(views)) {
    result.views[name] = { view: v };
    for (const motion of ["parked", "moving"]) {
      for (const profile of ["on", "off"]) {
        result.views[name][`${motion} ${profile}`] = await tab.eval(`(async () => {
          const s = window.soar, r = s.renderer, d = s.device, c = s.camera;
          s._capturing = true;
          try {
            c.position[0] = ${v.position[0]}; c.position[1] = ${v.position[1]}; c.position[2] = ${v.position[2]};
            c.azimuth = ${v.azimuth}; c.elevation = ${v.elevation}; c.fov = ${v.fov};
            const size = [${W}, ${H}];
            const target = d.createTexture({ size, format: s.canvasFormat, usage: GPUTextureUsage.RENDER_ATTACHMENT });
            const view = target.createView();
            const rad = Math.PI / 180;
            const moving = ${motion === "moving"};
            r.resetAccumulation();
            const ms = [];
            let kw = null;
            for (let i = 0; i < ${WARMUP + SAMPLES}; i++) {
              await d.queue.onSubmittedWorkDone();
              if (moving) {
                c.position[0] += 3 * Math.cos(c.elevation * rad) * Math.sin(c.azimuth * rad);
                c.position[1] += 3 * Math.cos(c.elevation * rad) * Math.cos(c.azimuth * rad);
              }
              r.setCameraMoving(moving);
              kw = { ...s._viewKwargs(), frameIndex: 9000 + i,
                     hazeHeightDependent: ${profile === "on"} };
              const t = performance.now();
              const ok = await r.drawFrame(view, s.canvasFormat, size, kw,
                                           { deltaSeconds: 1 / 30, waitForPipeline: true, lens: null, liveSteam: true });
              if (!ok) throw new Error("drawFrame did not march");
              await d.queue.onSubmittedWorkDone();
              if (i >= ${WARMUP}) ms.push(performance.now() - t);
            }
            target.destroy();
            ms.sort((a, b) => a - b);
            return { median: ms[ms.length >> 1], low: ms[0], high: ms[ms.length - 1],
                     haze: kw.haze, hazeHeightDependent: kw.hazeHeightDependent,
                     kind: r.rendererKind, tier: r.qualityTier, renderScale: r.renderScale };
          } finally {
            r.setCameraMoving(false);
            s._capturing = false;
          }
        })()`, 900000);
        const t = result.views[name][`${motion} ${profile}`];
        console.log(`${demo} ${name} ${motion}, height dependence ${profile}: ${t.median.toFixed(1)} ms ` +
                    `(${t.low.toFixed(1)}-${t.high.toFixed(1)}), ${t.kind} at ${t.tier}, scale ${t.renderScale}, haze ${t.haze.toFixed(3)}`);
      }
    }
  }
  console.log(`${demo}: ${JSON.stringify(result.screen)}`);
} finally {
  if (out) writeFileSync(out, JSON.stringify(result, null, 1));
  await tab.close(); server.close();
}
