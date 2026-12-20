// witness's frame along a flight, per tier: for replaying an auto-quality
// governor over (governor_replay.py). A flight is W held from a start, as
// the camera flies it (camera.js move: level, along the azimuth, wrapping
// at the periodic edges), FLIGHT_S long at the camera's speed. Each tier is
// chosen as the menu chooses it and its grid waited for; then the camera
// is put at every SPACING_M along the line in turn, marked moving, and the
// whole frame drawn (drawFrame as the live loop calls it, offscreen at the
// window's size, fenced on an idle queue, the live loop held off): one
// frame a point, in order, so the history behind each is a flight's.
//
//   node flight_frames.mjs DEMO OUT.json [WxH] [VIEW,VIEW]
//
// Each VIEW is a view of the demo in tier_views.json (under, down30): W held
// from there too, after the three flights below.
//
// The demo set is the folder in SOAR_DEMOS, or temp/witness-demos; only read.
// Needs a Chrome with --remote-debugging-port=9333 (or CDP_PORT's) and the card
// to itself.
import { readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { openTab, requireHardwareAdapter, serveTree } from "../../tools/soar_cdp.mjs";

const REPO = fileURLToPath(new URL("../..", import.meta.url)).replace(/\/$/, "");
const [demo, out, sizeArg, viewsArg] = process.argv.slice(2);
const [W, H] = (sizeArg ?? "1560x888").split("x").map(Number);
const FOV = 100;
const TIERS = ["high", "medium", "low", "minimal"];
const FLIGHT_S = 30;
const SPACING_M = 30;
// Starts (m, degrees): witness_flight's (the demo's opening view);
// Marigold's view down onto the water; and a level cruise through the
// cloud layer at half its height, across the sun (congestus's sun is at
// azimuth 100).
const FLIGHTS = {
  opening: null,
  water: { position: [0, 0, 300], azimuth: 90, elevation: -30 },
  cruise: { position: [10235, 10235, 1500], azimuth: 190, elevation: 0 },
};
for (const name of viewsArg?.split(",") ?? []) {
  const view = JSON.parse(readFileSync(new URL("tier_views.json", import.meta.url)))[demo]?.views[name];
  if (!view) throw new Error(`tier_views.json has no view ${name} of ${demo}`);
  FLIGHTS[name] = { position: view.position, azimuth: view.azimuth, elevation: view.elevation };
}

const server = await serveTree(`${REPO}/web`, { mounts: { "/soar/demos": process.env.SOAR_DEMOS ?? `${REPO}/temp/witness-demos` } });
const tab = await openTab(process.env.CDP_PORT ?? "9333");
const result = { demo, size: [W, H], fov: FOV, spacing_m: SPACING_M, flights: {} };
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
  await tab.eval(`window.soar.setQualityTier("high"); true`);
  await tab.eval(`(async () => { await window.soar.setRenderer("witness"); return true; })()`, 600000);
  await tab.waitFor(`window.soar.renderer.witnessActive`, 60000);
  const opening = await tab.eval(`(() => { const c = window.soar.camera;
    return { position: [...c.position], azimuth: c.azimuth, elevation: c.elevation, speed: c.speed }; })()`);
  result.speed = opening.speed;
  FLIGHTS.opening = { position: opening.position, azimuth: opening.azimuth, elevation: opening.elevation };
  // The line, as camera.js flies it: the camera's own translate and
  // constrain, SPACING_M at a time.
  for (const [name, start] of Object.entries(FLIGHTS)) {
    const points = await tab.eval(`(() => { const c = window.soar.camera;
      const keep = { position: [...c.position], azimuth: c.azimuth, elevation: c.elevation, speed: c.speed };
      c.position[0] = ${start.position[0]}; c.position[1] = ${start.position[1]}; c.position[2] = ${start.position[2]};
      c.azimuth = ${start.azimuth}; c.elevation = ${start.elevation};
      c.constrain();
      const n = Math.ceil(c.speed * ${FLIGHT_S} / ${SPACING_M});
      const pts = [];
      c.keys.add("w");
      const control = c.control;
      c.speed = ${SPACING_M} / 0.05;
      c.control = 1;
      for (let i = 0; i <= n; i++) {
        pts.push([...c.position]);
        c.move(0.05); c.constrain();
      }
      c.keys.delete("w");
      Object.assign(c, { azimuth: keep.azimuth, elevation: keep.elevation, speed: keep.speed, control });
      for (let k = 0; k < 3; k++) c.position[k] = keep.position[k];
      return pts; })()`);
    result.flights[name] = { start, points: points.length, tiers: {} };
    for (const tier of TIERS) {
      const ms = await tab.eval(`(async () => {
        const s = window.soar, r = s.renderer, d = s.device, c = s.camera;
        s.setQualityTier(${JSON.stringify(tier)});
        await r.witness.gridReady;
        const pts = ${JSON.stringify(points)};
        const size = [${W}, ${H}];
        const target = d.createTexture({ size, format: s.canvasFormat, usage: GPUTextureUsage.RENDER_ATTACHMENT });
        const view = target.createView();
        s._capturing = true;
        const ms = [];
        try {
          c.azimuth = ${start.azimuth}; c.elevation = ${start.elevation}; c.fov = ${FOV};
          for (let i = -4; i < pts.length; i++) {
            const p = pts[Math.max(i, 0)];
            c.position[0] = p[0]; c.position[1] = p[1]; c.position[2] = p[2];
            await d.queue.onSubmittedWorkDone();
            r.setCameraMoving(true);
            const t = performance.now();
            const ok = await r.drawFrame(view, s.canvasFormat, size, { ...s._viewKwargs(), frameIndex: 20000 + i },
                                         { deltaSeconds: 1 / 30, waitForPipeline: true, lens: null, liveSteam: true });
            if (!ok) throw new Error("drawFrame did not march");
            await d.queue.onSubmittedWorkDone();
            if (i >= 0) ms.push(+(performance.now() - t).toFixed(2));
          }
        } finally {
          target.destroy();
          r.setCameraMoving(false);
          s._capturing = false;
        }
        return ms;
      })()`, 1800000);
      result.flights[name].tiers[tier] = ms;
      const sorted = [...ms].sort((a, b) => a - b);
      const q = (f) => sorted[Math.floor(f * (sorted.length - 1))];
      console.log(`${name} ${tier}: ${ms.length} points, median ${q(0.5)} ms, ` +
                  `10-90 % ${q(0.1)}-${q(0.9)}, max ${q(1)}`);
    }
  }
} finally {
  if (out) writeFileSync(out, JSON.stringify(result));
  await tab.close(); server.close();
}
