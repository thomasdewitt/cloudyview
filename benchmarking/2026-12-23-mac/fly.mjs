// One demo flown in an ordinary Chrome window on the Mac: how long it takes to
// open, the tier the app picks for itself, and the time between frames in a
// slow flight at that tier and at the one above.
//
//   node benchmarking/2026-12-23-mac/fly.mjs --demo dycoms [--renderer glimpse]
//   node benchmarking/2026-12-23-mac/fly.mjs --city fly-less     (or fly-more)
//        [--auto 20] [--fly 8] [--tiers low,medium] [--window 1440x860]
//        [--profile DIR] [--name WORD] [--out FILE.jsonl] [--shots DIR]
//
// It starts a Chrome of its own, with a window, and stops it at the end. A
// frame here is a change of the app's frameIndex, so its time is the wait
// between pictures on the screen, never under the screen's beat; cardMs is
// what the app times on the card (renderer.witnessFrameMs), null over the city.
// Pipelines are timed from when each is asked for to when it is ready.
import { spawn } from "node:child_process";
import { appendFileSync, mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { openTab, requireHardwareAdapter, serveTree } from "../../tools/soar_cdp.mjs";

const argv = process.argv.slice(2);
const option = (name, fallback) => {
  const i = argv.indexOf(name);
  return i < 0 ? fallback : argv[i + 1];
};
const city = option("--city", null);
const demo = city ? "cyberpunk" : option("--demo", "dycoms");
const kind = option("--renderer", "glimpse");
const auto = Number(option("--auto", "20")), fly = Number(option("--fly", "8"));
const asked = option("--tiers", null)?.split(",") ?? null;
const [W, H] = option("--window", "1440x860").split("x").map(Number);
const port = option("--port", "9371");
const out = option("--out", null), shots = option("--shots", null);
const name = option("--name", "");
const profile = option("--profile", null) ?? mkdtempSync(join(tmpdir(), "soar-mac-"));
const chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";

const WRAP = `(() => { const P = GPUDevice.prototype, log = window.__made = [];
  for (const m of ["createRenderPipelineAsync", "createComputePipelineAsync"]) {
    const make = P[m];
    P[m] = function (d) {
      const row = { stage: d.fragment?.entryPoint ?? d.compute?.entryPoint, label: d.label ?? "",
                    asked: performance.now() };
      log.push(row);
      return make.call(this, d).then((x) => { row.ready = performance.now(); return x; });
    };
  }
  window.__lost = null;
  const request = GPUAdapter.prototype.requestDevice;
  GPUAdapter.prototype.requestDevice = async function (...a) {
    const d = await request.apply(this, a);
    d.lost.then((i) => { window.__lost = i.reason + ": " + i.message; });
    return d;
  };
})()`;

const server = await serveTree(option("--web", "web"));
const child = spawn(chrome, [`--remote-debugging-port=${port}`, `--user-data-dir=${profile}`,
  "--no-first-run", "--no-default-browser-check", "--disable-backgrounding-occluded-windows",
  "--disable-renderer-backgrounding", "--disable-background-timer-throttling",
  `--window-size=${W},${H}`, "--window-position=0,30", "about:blank"], { stdio: "ignore" });
const gone = new Promise((ok) => child.once("exit", ok));
let code = 0;
try {
  let tab = null;
  for (let i = 0; i < 80 && !tab; i++) {
    tab = await openTab(port).catch(() => null);
    if (!tab) await new Promise((r) => setTimeout(r, 250));
  }
  await tab.send("Page.addScriptToEvaluateOnNewDocument", { source: WRAP });
  await tab.send("Page.bringToFront");
  await tab.goto(`${server.base}/`);
  const adapter = await requireHardwareAdapter(tab);
  await tab.eval(`localStorage.setItem("soar.mode", "${city ? "cyberpunk" : "research"}");
    localStorage.setItem("soar.tutorialDone", "1");
    localStorage.setItem("soar.tutorialResearchDone", "1"); true`);
  if (city) {
    await tab.goto(`${server.base}/soar/`);
    await tab.waitFor(`!document.getElementById("capability").innerText.startsWith("Checking")`);
    await tab.eval(`window.__t0 = performance.now(); document.getElementById("${city}").click(); true`);
  } else {
    await tab.goto(`${server.base}/soar/?demo=${demo}&renderer=${kind}`);
    await tab.eval(`window.__t0 = 0; true`);
  }
  const open = `(() => { const L = document.getElementById("loading");
    if (L.classList.contains("failed") && !L.hidden) throw new Error(L.innerText);
    if (window.__lost) throw new Error("the device is lost: " + window.__lost);
    return window.soar?.scene && L.hidden && window.soar.frameIndex > 0
      && performance.now() - window.__t0; })()`;
  const drawn = await tab.waitFor(open, 300000);
  const settled = await tab.waitFor(`(() => { const s = window.soar;
    if (window.__lost) throw new Error("the device is lost: " + window.__lost);
    return !s._probe && s._confirmTimer === null && performance.now() - window.__t0; })()`, 120000);
  await tab.eval(`(() => {
    const s = window.soar, R = s.renderer, c = s.camera;
    if (s.ui.isOpen) s.resume({ capture: false });
    const home = { p: [...c.position], a: c.azimuth, e: c.elevation };
    window.__fly = async (seconds, tier) => {
      for (let i = 0; i < 3; i++) c.position[i] = home.p[i];
      c.azimuth = home.a; c.elevation = home.e;
      if (tier) { s.setQualityTier(tier); await new Promise((ok) => setTimeout(ok, 800)); }
      const frames = [], card = [], tiers = [];
      let last = s.frameIndex, at = null, was = null;
      const t0 = performance.now();
      c.keys.add("w"); s._wake("fly.mjs");
      await new Promise((ok) => {
        const beat = (now) => {
          if (R.qualityTier !== was) { was = R.qualityTier; tiers.push([(now - t0) / 1000, was]); }
          if (s.frameIndex !== last) {
            if (at !== null) frames.push(now - at);
            at = now; last = s.frameIndex;
            const ms = R.witnessFrameMs?.(); if (ms) card.push(ms);
          }
          if (now - t0 < seconds * 1000 && !window.__lost) requestAnimationFrame(beat); else ok();
        };
        requestAnimationFrame(beat);
      });
      c.keys.delete("w");
      const q = (v, p) => v.length ? [...v].sort((a, b) => a - b)[Math.min(v.length - 1, Math.floor(p * v.length))] : null;
      return { tier: R.qualityTier, kind: R.rendererKind, tiers, n: frames.length, lost: window.__lost,
               median: q(frames, .5), p95: q(frames, .95), worst: q(frames, 1), cardMs: q(card, .5),
               canvas: [s.canvas.width, s.canvas.height], dpr: devicePixelRatio,
               march: R._targets ? [R._targets.w, R._targets.h] : null,
               at: [...c.position], surface: c.surfacePosition && [...c.surfacePosition], azimuth: c.azimuth, elevation: c.elevation,
               exposure: s._viewKwargs().exposure, seen: document.visibilityState, moved: Math.hypot(...home.p.map((x, i) => c.position[i] - x)) };
    };
    return true; })()`);
  const shoot = async (what) => {
    if (!shots) return;
    mkdirSync(shots, { recursive: true });
    const { data } = await tab.send("Page.captureScreenshot", { format: "jpeg", quality: 88 });
    writeFileSync(join(shots, `${demo}${city ? `-${city}` : `-${kind}`}-${what}.jpg`), Buffer.from(data, "base64"));
  };
  const made = await tab.eval(`window.__made.filter((r) => r.ready).map((r) => ({ stage: r.stage, label: r.label,
    from: r.asked - window.__t0, took: r.ready - r.asked }))`);
  const rows = [];
  const flown = async (seconds, tier) => {
    const row = await tab.eval(`window.__fly(${seconds}, ${JSON.stringify(tier)})`, 120000);
    rows.push({ asked: tier ?? "auto", ...row });
    const f = (x) => (x === null || x === undefined ? "-" : x.toFixed(1));
    console.log(`  ${(tier ?? "auto").padEnd(8)} at ${row.tier.padEnd(8)} median ${f(row.median)} ms, p95 ${f(row.p95)}, worst ${f(row.worst)}; ` +
                `on the card ${f(row.cardMs)}; ${row.n} frames, march ${row.march?.join("x")}` +
                (tier ? "" : `; tiers ${row.tiers.map(([t, k]) => `${t.toFixed(1)} s ${k}`).join(", ")}`) +
                (row.lost ? `; DEVICE LOST ${row.lost}` : ""));
    await shoot(tier ?? "auto");
    if (row.lost) throw new Error(`the device is lost: ${row.lost}`);
    return row;
  };
  const slow = [...made].sort((a, b) => b.took - a.took);
  console.log(`# ${demo}${city ? ` (${city})` : ` ${kind}`} on ${adapter}: a picture after ${(drawn / 1000).toFixed(1)} s, ` +
              `a tier after ${(settled / 1000).toFixed(1)} s, ${made.length} programs, the slowest ` +
              slow.slice(0, 3).map((m) => `${m.stage} ${(m.took / 1000).toFixed(1)} s`).join(", "));
  const first = await flown(auto, null);
  console.log(`  canvas ${first.canvas.join("x")} at ${first.dpr} device pixels a point, ${first.seen}`);
  const order = ["minimal", "low", "medium", "high"];
  const here = order.indexOf(first.tier);
  const next = order[here + 1];
  // A tier up can be five times the time: not flown where that is over 0.6 s.
  const tiers = asked ?? [first.tier, ...(next && (first.cardMs ?? first.median) * 5 < 600 ? [next] : [])];
  for (const t of tiers) await flown(fly, t);
  if (out) appendFileSync(out, `${JSON.stringify({ name, demo, city, kind, adapter, drawn, settled, made, rows })}\n`);
  await tab.close();
} catch (err) {
  console.error(`fly: ${err.stack}`);
  if (out) appendFileSync(out, `${JSON.stringify({ name, demo, city, kind, failed: String(err.message) })}\n`);
  code = 2;
} finally {
  child.kill();
  await gone;
  server.close();
}
process.exit(code);
