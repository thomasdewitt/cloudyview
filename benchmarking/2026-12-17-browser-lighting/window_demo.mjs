// A demo flown with witness in a real window: a headed Chromium (x11,
// Vulkan) with --remote-debugging-port=9334, storage cleared but for the
// research mode and the tutorials done, auto quality on. Witness chosen from
// the demo's ready-made lighting at the sun the app opens with; the wait
// until witness draws; the auto tier's probe as the console says it; then
// W held from the opening view for FLY_S: the live loop's frames a second,
// the tier through it, the card's memory (nvidia-smi, less the baseline
// before the page) and Chrome's (the sum of its processes' PSS).
//   node window_demo.mjs DEMO OUT.json
// The window: Chromium started with --ozone-platform=x11 --enable-features=Vulkan
// --use-angle=vulkan --force-device-scale-factor=1 --window-size=1560,1000
// --remote-debugging-port=9334. The demos: the scratch set in
// temp/witness-demos (not in git), served at /soar/demos.
import { execFileSync } from "node:child_process";
import { readFileSync, readdirSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { openTab, requireHardwareAdapter, serveTree } from "../../tools/soar_cdp.mjs";

const REPO = fileURLToPath(new URL("../..", import.meta.url)).replace(/\/$/, "");
const [demo, out] = process.argv.slice(2);
const FLY_S = 20;
// After auto's flight: each tier set by hand (auto then off for the
// session), the camera back at the opening view, W held for TIER_S.
const TIER_S = 4;
const HAND_TIERS = ["minimal", "low", "medium", "high"];
const sleep = (ms) => new Promise((ok) => setTimeout(ok, ms));
const cardMiB = () => Number(execFileSync("nvidia-smi",
  ["--query-gpu=memory.used", "--format=csv,noheader,nounits"], { encoding: "utf8" }).trim());
// Chrome's memory: the PSS of every process of the browser on port 9334.
const chromePssMiB = () => {
  let kb = 0;
  for (const pid of readdirSync("/proc").filter((p) => /^\d+$/.test(p))) {
    try {
      if (!readFileSync(`/proc/${pid}/cmdline`, "utf8").includes("--remote-debugging-port=9334")) continue;
      const m = readFileSync(`/proc/${pid}/smaps_rollup`, "utf8").match(/^Pss:\s+(\d+) kB/m);
      if (m) kb += Number(m[1]);
    } catch { /* gone */ }
  }
  return kb / 1024;
};

const server = await serveTree(`${REPO}/web`, { mounts: { "/soar/demos": `${REPO}/temp/witness-demos` } });
const tab = await openTab("9334");
const said = [];
const result = { demo };
try {
  await tab.send("Runtime.enable");
  tab.onEvent((m) => {
    if (m.method === "Runtime.consoleAPICalled") {
      const text = m.params.args.map((a) => a.value ?? a.description ?? "").join(" ");
      if (/auto quality|soar:/.test(text)) said.push(`${(performance.now() / 1000).toFixed(2)} ${text}`);
    }
  });
  await tab.goto(`${server.base}/`);
  result.adapter = await requireHardwareAdapter(tab);
  await sleep(1000);
  result.baselineCardMiB = cardMiB();
  await tab.goto(`${server.base}/soar/`);
  await tab.eval(`localStorage.clear(); localStorage.setItem("soar.mode", "research");
    localStorage.setItem("soar.tutorialDone", "1"); localStorage.setItem("soar.tutorialResearchDone", "1"); true`);
  const tLoad = performance.now();
  await tab.goto(`${server.base}/soar/?demo=${demo}`);
  await tab.waitFor(`(() => { const L = document.getElementById("loading");
    if (L.classList.contains("failed") && !L.hidden) throw new Error(L.innerText);
    return window.soar?.scene && L.hidden; })()`, 900000);
  result.loadSeconds = (performance.now() - tLoad) / 1000;
  result.page = await tab.eval(`(() => { const s = window.soar, c = document.querySelector("canvas");
    s.resume?.({ capture: false });
    return { canvas: [c.width, c.height], sun: [s.sunAzimuth, s.sunElevation], auto: s.autoTier,
             lightings: s.sceneLightings.map((l) => l.sun ?? l), fits: s.readyMadeFitsTiling }; })()`);
  console.log(demo, JSON.stringify(result.page));
  const tW = performance.now();
  result.witness = await tab.eval(`(async () => { const s = window.soar;
    try { await s.setRenderer("witness"); } catch (err) { return { error: String(err?.message || err) }; }
    return { kind: s.renderer.rendererKind, toast: document.getElementById("toast")?.textContent ?? "" }; })()`, 900000);
  if (result.witness.error) throw new Error(`witness refused: ${result.witness.error}`);
  await tab.waitFor(`window.soar.renderer.witnessActive`, 600000);
  result.waitSeconds = (performance.now() - tW) / 1000;
  // The probe: until it has settled.
  const tP = performance.now();
  await tab.waitFor(`(() => { const s = window.soar; return s._autoTier && !s._probe && s._governor; })()`, 120000);
  result.probeSeconds = (performance.now() - tP) / 1000;
  result.autoTier = await tab.eval(`window.soar.renderer.qualityTier`);
  await sleep(500);
  // Flying: W held from the opening view.
  result.flight = await tab.eval(`(async () => { const s = window.soar;
    s.camera.keys.add("w"); s._wake("window_demo");
    const tiers = [];
    const f0 = s.frameIndex, t0 = performance.now();
    let last = performance.now(), worst = 0;
    const gaps = {};
    await new Promise((ok) => { const step = (now) => {
      worst = Math.max(worst, now - last);
      const t = s.renderer.qualityTier;
      (gaps[t] ??= []).push(now - last);
      last = now;
      tiers.push(t);
      if (now - t0 < ${FLY_S * 1000}) requestAnimationFrame(step); else ok(); };
      requestAnimationFrame(step); });
    const secs = (performance.now() - t0) / 1000;
    const rafByTier = Object.fromEntries(Object.entries(gaps).map(([t, g]) => {
      const o = [...g].sort((x, y) => x - y);
      return [t, { frames: o.length, seconds: o.reduce((a, b) => a + b, 0) / 1000,
                   median: o[o.length >> 1], p90: o[Math.floor(0.9 * (o.length - 1))] }]; }));
    return { seconds: secs, fps: (s.frameIndex - f0) / secs, worstRafMs: worst, rafByTier,
             tierStart: tiers[0], tierEnd: tiers.at(-1), tiers: [...new Set(tiers)] }; })()`, 120000);
  result.cardMiBFlying = cardMiB();
  result.cardMiBForPage = result.cardMiBFlying - result.baselineCardMiB;
  result.chromePssMiBFlying = chromePssMiB();
  await tab.eval(`window.soar.camera.keys.delete("w"); true`);
  const opening = await tab.eval(`(() => { const c = window.soar.camera.start ?? null;
    return null; })()`);
  result.byHand = {};
  for (const tier of HAND_TIERS) {
    result.byHand[tier] = await tab.eval(`(async () => { const s = window.soar, c = s.camera;
      s.setQualityTier(${JSON.stringify(tier)});
      await s.renderer.witness.gridReady;
      c.reset();
      s._wake("window_demo");
      await new Promise((ok) => setTimeout(ok, 1500));
      c.keys.add("w"); s._wake("window_demo");
      const f0 = s.frameIndex, t0 = performance.now();
      await new Promise((ok) => setTimeout(ok, ${TIER_S * 1000}));
      const secs = (performance.now() - t0) / 1000;
      const fps = (s.frameIndex - f0) / secs;
      c.keys.delete("w");
      return { fps, tier: s.renderer.qualityTier, auto: s.autoTier,
               scale: s.renderer.flightRenderScale }; })()`, 300000);
    result.byHand[tier].cardMiBForPage = cardMiB() - result.baselineCardMiB;
  }
  result.said = said;
  console.log(JSON.stringify(result, null, 1));
} finally {
  if (out) writeFileSync(out, JSON.stringify({ ...result, said }, null, 1));
  await tab.close(); server.close();
}
