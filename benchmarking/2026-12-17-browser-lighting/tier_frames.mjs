// witness's tiers as the app flies them: for one demo, each tier chosen as
// the Quality panel chooses it (viewer.setQualityTier), its grid of the
// depth toward the sun waited for, then the whole frame timed in Cirrus's
// three views (tier_times.py: the opening; under the cloud 2 degrees down;
// 300 m up, 30 degrees down toward the sun), all at the app's field of
// view of 100 degrees. A frame is drawFrame as the live loop calls it, into
// an offscreen target of the canvas's format, the camera moved 3 m a frame,
// fenced on an idle queue: the median of SAMPLES after WARMUP. Beside each
// tier, what the app put in force: the render scale, the marches a frame,
// the march's settings, the grid's divisor and bytes, and the words the
// frame wrote (the step, the ray on, the grid's texels a cell).
//
// A demo with no ready-made lighting gets one computed in the page at its
// own sun (the sun screen, PHOTONS photons).
//
//   node tier_frames.mjs VIEWS.json DEMO OUT.json [WxH]
//
// VIEWS.json: { demo: { views: { name: { position, azimuth, elevation } } } }
// from score_air.view_of (the page's coordinates are Python's). Needs a
// Chrome with --remote-debugging-port=9333 and the card to itself.
import { readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { openTab, requireHardwareAdapter, serveTree } from "../../tools/soar_cdp.mjs";

const REPO = fileURLToPath(new URL("../..", import.meta.url)).replace(/\/$/, "");
const [viewsPath, demo, out, sizeArg] = process.argv.slice(2);
const [W, H] = (sizeArg ?? "1920x1080").split("x").map(Number);
const FOV = 100;
const TIERS = ["minimal", "low", "medium", "high", "max"];
const WARMUP = 4, SAMPLES = 11;
const PHOTONS = 10_000_000;
const views = JSON.parse(readFileSync(viewsPath, "utf8"))[demo].views;

const server = await serveTree(`${REPO}/web`, { mounts: { "/soar/demos": `${REPO}/temp/witness-demos` } });
const tab = await openTab("9333");
const result = { demo, size: [W, H], fov: FOV, tiers: {} };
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
  // The tier first, by hand, so the lighting's grid is made as it asks.
  await tab.eval(`window.soar.setQualityTier("minimal"); true`);
  result.lighting = await tab.eval(`(async () => {
    const s = window.soar;
    const t0 = performance.now();
    if (s.sceneLightings.length && s.readyMadeFitsTiling) {
      await s.setRenderer("witness");
      return { readyMade: true, seconds: (performance.now() - t0) / 1000 };
    }
    s.setLightingPhotons(${PHOTONS});
    s.openSunScreen();
    await s.computeSunLighting();
    if (s.sunScreen) throw new Error(s.sunScreen.error ?? "the sun screen is still open");
    s.resume?.({ capture: false });
    return { readyMade: false, photons: ${PHOTONS}, seconds: (performance.now() - t0) / 1000 };
  })()`, 1800000);
  await tab.waitFor(`window.soar.renderer.witnessActive`, 60000);
  await tab.eval(`(() => { const s = window.soar, q = s.device.queue, write = q.writeBuffer.bind(q);
    window.__said = [];
    const say = s.ui.say.bind(s.ui);
    s.ui.say = (m, ...rest) => { window.__said.push(String(m)); return say(m, ...rest); };
    window.__params = null;
    q.writeBuffer = (buf, off, data, ...rest) => {
      const w = s.renderer.witness;
      if (w && buf === w.paramsBuf) {
        const bytes = ArrayBuffer.isView(data) ? data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength) : data.slice(0);
        const f = new Float32Array(bytes), u = new Uint32Array(bytes);
        window.__params = { step: f[11], onStep: f[71], near: f[40], tauTexelsACell: u[39] };
      }
      return write(buf, off, data, ...rest);
    };
    return true; })()`);

  for (const tier of TIERS) {
    const state = await tab.eval(`(async () => {
      const s = window.soar, r = s.renderer;
      window.__said.length = 0;
      const t0 = performance.now();
      s.setQualityTier(${JSON.stringify(tier)});
      const filling = r.witness.grid.wanted;
      await r.witness.gridReady;
      const fill = (performance.now() - t0) / 1000;
      await new Promise((ok) => setTimeout(ok, 300));
      return { tier: r.qualityTier, renderScale: r.flightRenderScale, spp: r.sppPerFrame,
               settings: r.witness.settings, grid: r.witness.grid, filled: filling,
               fillSeconds: fill, said: [...window.__said] };
    })()`, 900000);
    const times = {};
    for (const [name, v] of Object.entries(views)) {
      times[name] = await tab.eval(`(async () => {
        const s = window.soar, r = s.renderer, d = s.device, c = s.camera;
        s._capturing = true;
        try {
          c.position[0] = ${v.position[0]}; c.position[1] = ${v.position[1]}; c.position[2] = ${v.position[2]};
          c.azimuth = ${v.azimuth}; c.elevation = ${v.elevation}; c.fov = ${FOV};
          const size = [${W}, ${H}];
          const target = d.createTexture({ size, format: s.canvasFormat, usage: GPUTextureUsage.RENDER_ATTACHMENT });
          const view = target.createView();
          const rad = Math.PI / 180;
          window.__params = null;
          r.witness._written = { frame: null, meter: null };
          const ms = [];
          for (let i = 0; i < ${WARMUP + SAMPLES}; i++) {
            await d.queue.onSubmittedWorkDone();
            c.position[0] += 3 * Math.cos(c.elevation * rad) * Math.sin(c.azimuth * rad);
            c.position[1] += 3 * Math.cos(c.elevation * rad) * Math.cos(c.azimuth * rad);
            r.setCameraMoving(true);
            const t = performance.now();
            const ok = await r.drawFrame(view, s.canvasFormat, size, { ...s._viewKwargs(), frameIndex: 5000 + i },
                                         { deltaSeconds: 1 / 30, waitForPipeline: true, lens: null, liveSteam: true });
            if (!ok) throw new Error("drawFrame did not march");
            await d.queue.onSubmittedWorkDone();
            if (i >= ${WARMUP}) ms.push(performance.now() - t);
          }
          target.destroy();
          ms.sort((a, b) => a - b);
          return { median: ms[ms.length >> 1], low: ms[0], high: ms[ms.length - 1],
                   render: [Math.round(${W} * r.renderScale), Math.round(${H} * r.renderScale)],
                   params: window.__params };
        } finally {
          r.setCameraMoving(false);
          s._capturing = false;
        }
      })()`, 900000);
    }
    result.tiers[tier] = { state, times };
    const g = state.grid;
    console.log(`${demo} ${tier}: scale ${state.renderScale}, ${state.spp} a frame, step ${state.settings.stepVoxels}, ` +
                `on ${state.settings.onStepVoxels}, near ${state.settings.nearVoxels}, grid ${state.settings.grid} -> /${g.divisor} ` +
                `(${(g.bytes / 2 ** 30).toFixed(2)} GiB)` +
                (state.filled !== null ? `, filled in ${state.fillSeconds.toFixed(2)} s` : "") +
                (state.said.length ? `; said: ${JSON.stringify(state.said)}` : ""));
    for (const [name, t] of Object.entries(times)) {
      console.log(`  ${name}: ${t.median.toFixed(1)} ms (${t.low.toFixed(1)}-${t.high.toFixed(1)}) at ` +
                  `${t.render.join("x")}; words ${JSON.stringify(t.params)}`);
    }
  }
  result.memory = await tab.eval(`(async () => (performance.memory ? performance.memory.usedJSHeapSize : null))()`);
} finally {
  if (out) writeFileSync(out, JSON.stringify(result, null, 1));
  await tab.close(); server.close();
}
