// How long a visitor who has never been waits for the city's shaders: each
// trial is a new Chrome with an empty profile and every shader cache off, that
// opens soar, clicks into cyberpunk and flies.
//
//   node benchmarking/2026-12-22-city-compile/compile.mjs --chrome PATH \
//        [--card nvidia|radeon] [--trials 3] [--serial] [--web web] \
//        [--port 9371] [--out FILE.jsonl] [--name WORD]
//
// Each pipeline is timed from when it is asked for to when it is ready; with
// --serial each is asked for when the one before is ready, which gives what
// it costs alone. Waits for the lock are the caller's (flock).

import { spawn } from "node:child_process";
import { appendFileSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { openTab, requireHardwareAdapter, serveTree } from "../../tools/soar_cdp.mjs";

const argv = process.argv.slice(2);
const option = (name, fallback) => {
  const i = argv.indexOf(name);
  return i < 0 ? fallback : argv[i + 1];
};
const chrome = option("--chrome", null);
const card = option("--card", "nvidia");
const trials = Number(option("--trials", "3"));
const serial = argv.includes("--serial");
const port = option("--port", "9371");
const out = option("--out", null);
const name = option("--name", "stock");
if (!chrome || !["nvidia", "radeon"].includes(card)) {
  console.error("compile.mjs: --chrome PATH, and --card nvidia or radeon");
  process.exit(2);
}

const WRAP = `(() => {
  const P = GPUDevice.prototype, log = window.__made = [];
  let last = Promise.resolve();
  for (const m of ["createRenderPipelineAsync", "createComputePipelineAsync"]) {
    const make = P[m];
    P[m] = function (d) {
      const row = { label: d.label ?? "", stage: d.fragment?.entryPoint ?? d.compute?.entryPoint,
                    asked: performance.now() };
      log.push(row);
      const go = () => { row.start = performance.now(); return make.call(this, d); };
      const p = ${serial} ? last.then(go, go) : go();
      last = p.catch(() => {});
      return p.then((x) => { row.ready = performance.now(); return x; });
    };
  }
  for (const m of ["createRenderPipeline", "createComputePipeline", "createShaderModule"]) {
    const make = P[m];
    P[m] = function (d) {
      const row = { label: d.label ?? "", stage: m === "createShaderModule" ? "(module)"
                      : (d.fragment?.entryPoint ?? d.compute?.entryPoint) + " (sync)",
                    asked: performance.now() };
      log.push(row);
      const x = make.call(this, d);
      row.start = row.asked; row.ready = performance.now();
      return x;
    };
  }
})()`;

const server = await serveTree(option("--web", "web"));
const env = { ...process.env, __GL_SHADER_DISK_CACHE: "0", MESA_SHADER_CACHE_DISABLE: "true",
              VK_DRIVER_FILES: `/usr/share/vulkan/icd.d/${card}_icd.x86_64.json` };
const rows = [];
for (let trial = 0; trial < trials; trial++) {
  const profile = mkdtempSync(join(tmpdir(), "soar-compile-"));
  const child = spawn(chrome, ["--headless=new", `--remote-debugging-port=${port}`,
    `--user-data-dir=${profile}`, "--enable-features=Vulkan", "--use-angle=vulkan",
    "--disable-vulkan-surface", "--disable-gpu-shader-disk-cache", "--no-first-run",
    "--window-size=1920,1080", "about:blank"], { env, stdio: "ignore" });
  const gone = new Promise((ok) => child.once("exit", ok));
  try {
    let tab = null;
    for (let i = 0; i < 60 && !tab; i++) {
      tab = await openTab(port).catch(() => null);
      if (!tab) await new Promise((r) => setTimeout(r, 250));
    }
    await tab.send("Page.addScriptToEvaluateOnNewDocument", { source: WRAP });
    await tab.goto(`${server.base}/soar/`);
    const adapter = await requireHardwareAdapter(tab);
    await tab.eval(`localStorage.setItem("soar.mode", "cyberpunk");
      localStorage.setItem("soar.tutorialDone", "1"); true`);
    await tab.goto(`${server.base}/soar/`);
    await tab.waitFor(`!document.getElementById("capability").innerText.startsWith("Checking")`);
    await tab.eval(`window.__t0 = performance.now();
      document.getElementById("${option("--button", "fly-less")}").click(); true`);
    const flying = await tab.waitFor(`(() => { const L = document.getElementById("loading");
      if (L.classList.contains("failed") && !L.hidden) throw new Error(L.innerText);
      return window.soar?.scene && L.hidden && performance.now() - window.__t0; })()`, 400000);
    // The first picture: a frame drawn, not the loading screen gone.
    const drawn = await tab.waitFor(`window.soar.frameIndex > 0
      && performance.now() - window.__t0`, 400000);
    await tab.waitFor(`window.__made.every((r) => r.ready)`, 400000);
    const made = await tab.eval(`window.__made.map((r) => ({ stage: r.stage, label: r.label,
      start: r.start - window.__t0, ready: r.ready - window.__t0 }))`);
    rows.push({ name, card, adapter, serial, trial, flying, drawn, made });
    if (out) appendFileSync(out, `${JSON.stringify(rows.at(-1))}\n`);
    console.log(`${name} ${card} (${adapter}) trial ${trial}: loaded after ${(flying / 1000).toFixed(1)} s, a picture at ${(drawn / 1000).toFixed(1)} s, ` +
                `the last program ready at ${(Math.max(...made.map((r) => r.ready)) / 1000).toFixed(1)} s`);
    await tab.close();
  } finally {
    child.kill();
    await gone;
    rmSync(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
  }
}
const median = (v) => v.sort((a, b) => a - b)[Math.floor(v.length / 2)];
const stages = new Map();
for (const r of rows) for (const m of r.made) {
  const key = `${m.stage}${m.label.includes("|") ? "" : ` ${m.label}`}`;
  if (!stages.has(key)) stages.set(key, []);
  stages.get(key).push(m);
}
console.log("  seconds  from    to     stage");
for (const [key, v] of [...stages].map(([k, v]) => [k, {
  took: median(v.map((m) => m.ready - m.start)), start: median(v.map((m) => m.start)),
  ready: median(v.map((m) => m.ready)), n: v.length }])
  .sort((a, b) => b[1].took - a[1].took).slice(0, 45)) {
  if (v.took < 20) continue;
  console.log(`  ${(v.took / 1000).toFixed(2).padStart(6)}  ${(v.start / 1000).toFixed(1).padStart(5)} ` +
              `${(v.ready / 1000).toFixed(1).padStart(5)}   ${key}${v.n > rows.length ? ` (${v.n / rows.length} of it)` : ""}`);
}
server.close();
process.exit(0);
