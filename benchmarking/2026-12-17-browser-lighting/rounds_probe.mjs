// A walk's shape at several photon counts: every batch's report (photons
// done, round, seconds since the walk began), round by round, through the
// sun screen's own path (computeSunLighting). congestus over the sea, the
// loop held; a computation at another sun first, to warm the page, then
// the sun 200/40 at each count asked for.
//
//   node benchmarking/2026-12-17-browser-lighting/rounds_probe.mjs OUT.json N1 N2 ...
//
// OUT.json: per count, the totals and every batch's report.
// Needs a Chrome with WebGPU on --remote-debugging-port=9333 (CLAUDE.md)
// and the demos with a congestus lighting under temp/witness-demos.
import { writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { openTab, serveTree } from "../../tools/soar_cdp.mjs";
const REPO = fileURLToPath(new URL("../..", import.meta.url)).replace(/\/$/, "");
const [outPath, ...countArgs] = process.argv.slice(2);
const counts = countArgs.map(Number);
const server = await serveTree(`${REPO}/web`, { mounts: { "/soar/demos": `${REPO}/temp/witness-demos` } });
const tab = await openTab("9333");
const results = [];
try {
  await tab.send("Emulation.setDeviceMetricsOverride", { width: 1920, height: 1080, deviceScaleFactor: 1, mobile: false });
  await tab.goto(`${server.base}/soar/`);
  await tab.eval(`localStorage.clear(); localStorage.setItem("soar.mode", "research");
    localStorage.setItem("soar.tutorialDone", "1"); localStorage.setItem("soar.tutorialResearchDone", "1"); true`);
  await tab.goto(`${server.base}/soar/?demo=congestus&renderer=witness`);
  await tab.waitFor(`window.soar?.scene && document.getElementById("loading").hidden && window.soar.renderer.witnessActive`, 600000);
  await tab.eval(`(async () => {
    const LB = await import("${server.base}/soar/lightbake.js");
    const bake = LB.LightBaker.prototype.bake;
    window.__reports = [];
    LB.LightBaker.prototype.bake = async function (opts) {
      const on = opts.onProgress;
      return bake.call(this, { ...opts, onProgress: (r) => {
        window.__reports.push({ ...r, at: performance.now() }); on?.(r); } });
    };
    return true;
  })()`);
  const runs = [[250, 30, 1_000_000, "warm-up"], ...counts.map((n) => [200, 40, n, "measured"])];
  for (const [az, el, photons, kind] of runs) {
    const r = await tab.eval(`(async () => {
      const s = window.soar;
      s._capturing = true;
      try {
        const recipe = s.sunScreenRecipe.bind(s);
        s.sunScreenRecipe = () => ({ ...recipe(), photons: ${photons} });
        s.openSunScreen();
        s.setSun({ azimuth: ${az}, elevation: ${el} });
        window.__reports.length = 0;
        const t0 = performance.now();
        await s.computeSunLighting();
        const total = (performance.now() - t0) / 1000;
        delete s.sunScreenRecipe;
        return { total, last: s.lastLighting, reports: window.__reports.map((x) => ({
          photons: x.photons, round: x.round, seconds: x.seconds, at: (x.at - t0) / 1000 })) };
      } finally { s._capturing = false; }
    })()`, 1800000);
    const st = r.last.stats;
    console.log(`${kind} sun ${az}/${el}, ${photons.toLocaleString("en-US")} photons: ${r.total.toFixed(2)} s in all; ` +
                `bake ${r.last.walkSeconds.toFixed(2)} s, walk ${st.seconds.toFixed(2)} s, ` +
                `${st.dispatches} dispatches, lanes ${st.lanes}, ${r.reports.length} reports`);
    if (kind === "measured") {
      const perRound = photons / st.rounds;
      let prevEnd = 0;
      for (let k = 0; k < st.rounds; k++) {
        const rr = r.reports.filter((x) => x.round === k);
        const done = (x) => x.photons - k * perRound;
        const when = (share) => rr.find((x) => done(x) >= share * perRound)?.seconds;
        const end = rr.at(-1).seconds;
        console.log(`  round ${k}: ${(end - prevEnd).toFixed(3)} s, ${rr.length} batches; ` +
                    `first report ${(rr[0].seconds - prevEnd).toFixed(3)} s in, ` +
                    `50% at ${(when(0.5) - prevEnd).toFixed(3)}, 90% at ${(when(0.9) - prevEnd).toFixed(3)}, ` +
                    `99% at ${(when(0.99) - prevEnd).toFixed(3)}`);
        prevEnd = end;
      }
      results.push({ photons, total: r.total, bake: r.last.walkSeconds, walk: st.seconds,
                     rounds: st.rounds, lanes: st.lanes, reports: r.reports });
    }
  }
} finally {
  writeFileSync(outPath, JSON.stringify(results));
  await tab.close();
  server.close();
}
