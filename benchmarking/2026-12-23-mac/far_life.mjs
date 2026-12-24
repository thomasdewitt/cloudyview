// When glimpse's coarse copies of the field come and go in the app: a demo
// opened with auto quality, then flown while the tier is changed by hand.
//   node benchmarking/2026-12-23-mac/far_life.mjs [--steps] [--demo dycoms] [--fly 1.5] [--window 1440x860] [--dpr 2] [--web web]
import { spawn } from "node:child_process";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { openTab, requireHardwareAdapter, serveTree } from "../../tools/soar_cdp.mjs";
const argv = process.argv.slice(2);
const option = (n, f) => { const i = argv.indexOf(n); return i < 0 ? f : argv[i + 1]; };
const demo = option("--demo", "dycoms"), port = option("--port", "9381");
const [W, H] = option("--window", "1440x860").split("x").map(Number);
const server = await serveTree(option("--web", "web"), { mounts: { "/soar/demos": "web/soar/demos" } });
const child = spawn("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  ["--headless=new", `--remote-debugging-port=${port}`, `--user-data-dir=${mkdtempSync(join(tmpdir(), "soar-far-"))}`,
   "--no-first-run", `--window-size=${W},${H}`, "about:blank"], { stdio: "ignore" });
const gone = new Promise((ok) => child.once("exit", ok));
let code = 0;
try {
  let tab = null;
  for (let i = 0; i < 80 && !tab; i++) {
    tab = await openTab(port).catch(() => null);
    if (!tab) await new Promise((r) => setTimeout(r, 250));
  }
  await tab.send("Emulation.setDeviceMetricsOverride", { width: W, height: H, deviceScaleFactor: Number(option("--dpr", "2")), mobile: false });
  await tab.goto(`${server.base}/`);
  await requireHardwareAdapter(tab);
  await tab.eval(`localStorage.setItem("soar.mode", "research"); localStorage.setItem("soar.tutorialDone", "1");
    localStorage.setItem("soar.tutorialResearchDone", "1"); true`);
  await tab.goto(`${server.base}/soar/?demo=${demo}&renderer=glimpse`);
  const log = await tab.eval(`(async () => {
    const rows = [], said = [], t0 = performance.now(), info = console.info, err = console.error;
    console.info = (...a) => { said.push(((performance.now() - t0) / 1000).toFixed(2) + " " + a.join(" ")); info(...a); };
    console.error = (...a) => { said.push("ERROR " + a.join(" ")); err(...a); };
    let last = "";
    const look = () => { const s = window.soar, r = s?.renderer, q = r?.quick; if (!q) return;
      const f = q.field.far ?? null; const now = [r.qualityTier, s._probe ? "probing" : "", q.farMaking ? "making" : "",
        f ? "copy " + f.tex.width + "x" + f.tex.height + "x" + f.tex.depthOrArrayLayers + " " + f.tex.mipLevelCount : "no copy"].filter(Boolean).join(", ");
      if (now !== last) rows.push(((performance.now() - t0) / 1000).toFixed(2) + " " + (last = now)); };
    const timer = setInterval(look, 4);
    while (!(window.soar?.scene && document.getElementById("loading").hidden)) await new Promise((ok) => setTimeout(ok, 20));
    rows.push(((performance.now() - t0) / 1000).toFixed(2) + " open");
    const s = window.soar, r = s.renderer; if (s.ui.isOpen) s.resume({ capture: false });
    s.camera.keys.add("w"); s._wake("far_life");
    // Until the probe's last word, its second look where it takes one.
    const until = performance.now() + 25000;
    await new Promise((ok) => setTimeout(ok, 500));
    while ((s._probe || s._confirmTimer !== null) && performance.now() < until) await new Promise((ok) => setTimeout(ok, 20));
    const gaps = async (ms) => { const from = performance.now(); let n = s.frameIndex, at = from, worst = 0; const all = [];
      while (performance.now() - from < ms) { await new Promise((ok) => setTimeout(ok, 1));
        if (s.frameIndex !== n) { const t = performance.now(); all.push(t - at); worst = Math.max(worst, t - at); at = t; n = s.frameIndex; } }
      all.sort((a, b) => a - b); return "median " + all[all.length >> 1]?.toFixed(1) + " worst " + worst.toFixed(1) + " ms of " + all.length; };
    const steps = { settled: r.qualityTier };
    steps.settledFlies = await gaps(${Number(option("--fly", "1.5")) * 1000});
    steps.cardMs = r.witnessFrameMs(); steps.after = r.qualityTier;
    if (!${argv.includes("--steps")}) { clearInterval(timer); s.camera.keys.delete("w"); return { rows, said, steps }; }
    s.setQualityTier("low"); await new Promise((ok) => setTimeout(ok, 1500)); steps.low = await gaps(2000);
    s.setQualityTier("medium"); await new Promise((ok) => setTimeout(ok, 800)); steps.mediumHolds = (r.quick.field.far ?? null) !== null;
    s.setQualityTier("low"); const t = performance.now(); const during = gaps(1000);
    while (!r.quick.field.far && performance.now() - t < 5000) await new Promise((ok) => setTimeout(ok, 1));
    steps.madeInFlightMs = Math.round(performance.now() - t); steps.whileMaking = await during;
    s.camera.keys.delete("w"); clearInterval(timer);
    return { rows, said, steps }; })()`, 120000);
  console.log(log.rows.join("\n")); console.log(log.said.filter((x) => /auto quality|ERROR/.test(x)).join("\n")); console.log(JSON.stringify(log.steps, null, 1));
  await tab.close();
} catch (e) { console.error(e.stack); code = 2; } finally { child.kill(); await gone; server.close(); }
process.exit(code);
