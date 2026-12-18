// Where a lighting computed in the page spends its time: congestus, two
// suns in a row (250/30, then 200/40) through the sun screen's own path
// (computeSunLighting), every stage wrapped in the page and timed from the
// start of the computation.
//
//   node benchmarking/2026-12-17-browser-lighting/stage_probe.mjs held|live \
//        [--photons N] [--profile]
//
// held: the live loop held off; live: drawing, as a reader sees it.
// --photons: in place of the lighting file's count. --profile: Chrome's CPU
// profiler over the second sun, self and inclusive time by function.
// Needs a Chrome with WebGPU on --remote-debugging-port=9333 (CLAUDE.md)
// and the demos with a congestus lighting under temp/witness-demos.
import { fileURLToPath } from "node:url";
import { openTab, serveTree } from "../../tools/soar_cdp.mjs";
const REPO = fileURLToPath(new URL("../..", import.meta.url)).replace(/\/$/, "");
const held = process.argv[2] === "held";
const profileSecond = process.argv.includes("--profile");
const photonsAt = process.argv.indexOf("--photons");
const photons = photonsAt > 0 ? Number(process.argv[photonsAt + 1]) : null;
const suns = [[250, 30], [200, 40]];
const server = await serveTree(`${REPO}/web`, { mounts: { "/soar/demos": `${REPO}/temp/witness-demos` } });
const tab = await openTab("9333");
try {
  await tab.send("Emulation.setDeviceMetricsOverride", { width: 1920, height: 1080, deviceScaleFactor: 1, mobile: false });
  await tab.goto(`${server.base}/soar/`);
  await tab.eval(`localStorage.clear(); localStorage.setItem("soar.mode", "research");
    localStorage.setItem("soar.tutorialDone", "1"); localStorage.setItem("soar.tutorialResearchDone", "1"); true`);
  await tab.goto(`${server.base}/soar/?demo=congestus&renderer=witness`);
  await tab.waitFor(`window.soar?.scene && document.getElementById("loading").hidden && window.soar.renderer.witnessActive`, 600000);
  await tab.eval(`(async () => {
    const s = window.soar;
    const base = "${server.base}/soar/";
    const [LB, LM, BR, WS] = await Promise.all(["lightbake.js", "lightmarch.js", "bricks.js",
      "witnessscreen.js"].map((m) => import(base + m)));
    const log = window.__stages = [];
    window.__t0 = 0;
    const wrap = (obj, key, name) => {
      const f = obj[key];
      obj[key] = async function (...args) {
        const t = performance.now();
        try { return await f.apply(this, args); }
        finally { log.push([name, t - window.__t0, performance.now() - t]); }
      };
    };
    wrap(LB.LightBaker, "create", "LightBaker.create");
    wrap(LB.LightBaker.prototype, "majorants", "  bake majorants");
    {
      const read = LB.LightBaker.prototype._read;
      LB.LightBaker.prototype._read = async function (buffer, size = buffer.size) {
        const t = performance.now();
        try { return await read.call(this, buffer, size); }
        finally { log.push(["    _read " + (size / 2 ** 20).toFixed(1) + " MiB " + (buffer.label ?? ""),
                            t - window.__t0, performance.now() - t]); }
      };
    }
    wrap(LM.LightMarcher, "create", "LightMarcher.create");
    wrap(LM.LightMarcher.prototype, "_sunTau", "  march _sunTau");
    wrap(LM.LightMarcher.prototype, "_upTable", "  march _upTable");
    wrap(BR.BrickBuilder, "create", "  BrickBuilder.create");
    wrap(WS.WitnessScreen, "create", "WitnessScreen.create");
    wrap(s.renderer, "prepareWitness", "renderer.prepareWitness");
    // The photons the probe asks for, in place of the file's count.
    if (${photons} !== null) {
      const recipe = s.sunScreenRecipe.bind(s);
      s.sunScreenRecipe = () => ({ ...recipe(), photons: ${photons} });
    }
    const bake = LB.LightBaker.prototype.bake;
    LB.LightBaker.prototype.bake = async function (opts) {
      const t = performance.now();
      let first = null, last = null;
      const on = opts.onProgress;
      try {
        return await bake.call(this, { ...opts, onProgress: (p) => {
          const now = performance.now();
          first ??= now; last = now; on?.(p); } });
      } finally {
        const end = performance.now();
        log.push(["bake", t - window.__t0, end - t]);
        log.push(["  bake to first batch", t - window.__t0, first - t]);
        log.push(["  bake after last batch", last - window.__t0, end - last]);
      }
    };
    return true;
  })()`);
  for (const [i, [az, el]] of suns.entries()) {
    const profiling = profileSecond && i === 1;
    if (profiling) {
      await tab.send("Profiler.enable");
      await tab.send("Profiler.setSamplingInterval", { interval: 500 });
      await tab.send("Profiler.start");
    }
    const r = await tab.eval(`(async () => {
      const s = window.soar;
      if (${held}) s._capturing = true;
      try {
        s.openSunScreen();
        s.setSun({ azimuth: ${az}, elevation: ${el} });
        window.__stages.length = 0;
        window.__t0 = performance.now();
        await s.computeSunLighting();
        const total = performance.now() - window.__t0;
        return { total, stages: window.__stages.slice(), last: s.lastLighting,
                 kind: s.renderer.rendererKind, said: document.getElementById("toast").textContent };
      } finally { s._capturing = false; }
    })()`, 1800000);
    console.log(`sun ${az},${el} (${held ? "loop held" : "loop drawing"}, ` +
                `${r.last?.photons?.toLocaleString("en-US")} photons): ${(r.total / 1000).toFixed(2)} s in all; ` +
                `walk ${r.last?.walkSeconds?.toFixed(2)} s; drawing ${r.kind}; "${r.said}"`);
    for (const [name, at, ms] of r.stages.sort((a, b) => a[1] - b[1])) {
      console.log(`  ${name.padEnd(26)} at ${(at / 1000).toFixed(2).padStart(6)} s  takes ${(ms / 1000).toFixed(3).padStart(7)} s`);
    }
    if (profiling) {
      const { profile } = await tab.send("Profiler.stop");
      const byId = new Map(profile.nodes.map((n) => [n.id, n]));
      const parent = new Map();
      for (const n of profile.nodes) for (const c of n.children ?? []) parent.set(c, n.id);
      const name = (n) => `${n.callFrame.functionName || "(anon)"} ${n.callFrame.url.split("/").pop()}:${n.callFrame.lineNumber + 1}`;
      const self = new Map(), incl = new Map();
      for (let k = 0; k < profile.samples.length; k++) {
        const dt = (profile.timeDeltas[k + 1] ?? 0) / 1000;
        let n = byId.get(profile.samples[k]);
        self.set(name(n), (self.get(name(n)) ?? 0) + dt);
        const seen = new Set();
        for (let id = n.id; id !== undefined; id = parent.get(id)) {
          const nm = name(byId.get(id));
          if (seen.has(nm)) continue;
          seen.add(nm);
          incl.set(nm, (incl.get(nm) ?? 0) + dt);
        }
      }
      const top = (m, k) => [...m].sort((a, b) => b[1] - a[1]).slice(0, k);
      console.log("  self time, ms:");
      for (const [nm, ms] of top(self, 18)) console.log(`    ${ms.toFixed(0).padStart(7)}  ${nm}`);
      console.log("  inclusive, ms (soar's own functions):");
      for (const [nm, ms] of top(new Map([...incl].filter(([nm]) => /\.js:/.test(nm) && !/^\(/.test(nm))), 30)) {
        console.log(`    ${ms.toFixed(0).padStart(7)}  ${nm}`);
      }
    }
    await new Promise((res) => setTimeout(res, 3000));
  }
} finally { await tab.close(); server.close(); }
