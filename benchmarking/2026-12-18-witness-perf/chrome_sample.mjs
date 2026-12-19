// Time witness's sample in a real Chrome (Tint and Dawn, which is what
// ships), at each tier's own render size, on the views tier_profile.py times
// in the Python host.
//
//   node benchmarking/2026-12-18-witness-perf/chrome_sample.mjs \
//       --web web --demos DIR --demo dycoms --cdp 9334 \
//       [--tiers minimal,low] [--views opening,under,down30] \
//       [--window 1920x1080] [--passes screen,plain,compute] [--out FILE.jsonl]
//       [--set lodDegrees=1.2,stepVoxels=2] [--scale 0.125] [--view NAME:x,y,z,az,el]
//       [--sweep "lodDegrees=0;lodDegrees=0.6;lodDegrees=0.6,closeAt=0.01"]
//       [--band-pixels 2048,16384]
//
// DIR is a demo set whose meta.json names a lighting (the draft's scratch
// set); it is served, not written. --web is a checkout's web/ (another
// commit's: git archive COMMIT web cloudyview/soar | tar -x -C SCRATCH, the
// tree's symlinks into cloudyview/soar need that too).
//
// Which card: the Chrome's. One on the integrated Radeon, beside whatever
// else uses the fast card:
//
//   VK_LOADER_DRIVERS_SELECT='radeon*' chrome --headless=new \
//       --remote-debugging-port=9334 --user-data-dir=SCRATCH \
//       --enable-features=Vulkan --use-angle=vulkan --disable-vulkan-surface
//
// What is timed, with the live loop held off, each draw fenced by
// onSubmittedWorkDone, the median of SAMPLES after WARMUP (a row's ms_min
// and ms_max are the fastest and the slowest):
//
//   screen    lm_screen as the frame draws it: one ray a pixel into the
//             sample's and the motion guide's targets, tone mapped
//             (tools/witness_flight.mjs times this at the window's size);
//   plain     the same without the motion guide;
//   compute   lm_pixel, the entry the Python host times
//             (LightMarcher.render's seconds: its first band of 8 rows and
//             a fence a band are in it);
//   bands     screen cut into bands of --band-pixels pixels each
//             (web/soar/bands.js), spread over the picture and as strips:
//             whole_ms the picture in one pass, ms all its bands submitted
//             at once and fenced once, cpu_ms the page's time making them,
//             and each band's own time when each is fenced (mean, median,
//             the longest).
//
// The picture is the tier's render scale of --window (--scale: another),
// the march the tier's own (QUALITY_PRESETS[tier].witness) with --set's
// settings in place of the tier's (given to the screen through setSettings,
// as a tier's are), the views tier_views.json's and --view's.

import { readFileSync, appendFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const repo = join(here, "..", "..");
const { openTab, requireHardwareAdapter, serveTree } =
  await import(join(repo, "tools", "soar_cdp.mjs"));

const argv = process.argv.slice(2);
const option = (name, fallback) => {
  const i = argv.indexOf(name);
  return i < 0 ? fallback : argv[i + 1];
};
const webDir = option("--web", join(repo, "web"));
const demosDir = option("--demos", null);
const demo = option("--demo", null);
const cdpPort = option("--cdp", "9334");
const tiers = option("--tiers", "minimal,low").split(",");
const viewNames = option("--views", "opening,under,down30").split(",");
const [W, H] = option("--window", "1920x1080").split("x").map(Number);
const passes = option("--passes", "screen,plain,compute").split(",");
const out = option("--out", null);
const scale = option("--scale", null);
const bandPixels = option("--band-pixels", "2048,16384").split(",").map(Number);
const parseSet = (text) => Object.fromEntries(text.split(",").filter(Boolean)
  .map((item) => { const [k, v] = item.split("="); return [k, Number(v)]; }));
// --sweep "a=1;a=2,b=3;": several sets of settings in one load of the page,
// each view timed with each in turn (an empty one is the tier's own).
const sweeps = option("--sweep", null) === null ? [parseSet(option("--set", ""))]
  : option("--sweep", null).split(";").map(parseSet);
const WARMUP = 2;
const SAMPLES = 9;
if (!demosDir || !demo) {
  console.error("usage: chrome_sample.mjs --demos DIR --demo ID [--web web] " +
                "[--cdp 9334] [--tiers ...] [--views ...] [--window WxH] " +
                "[--passes screen,plain,compute] [--out FILE.jsonl]");
  process.exit(2);
}
const spec = JSON.parse(readFileSync(
  join(repo, "benchmarking/2026-12-17-browser-lighting/tier_views.json")))[demo];
if (!spec) {
  console.error(`tier_views.json has no ${demo}`);
  process.exit(2);
}
argv.forEach((a, i) => {
  if (a !== "--view") return;
  const [name, numbers] = argv[i + 1].split(":");
  const [x, y, z, azimuth, elevation] = numbers.split(",").map(Number);
  spec.views[name] = { position: [x, y, z], azimuth, elevation };
});

const server = await serveTree(webDir, { mounts: { "/soar/demos": demosDir } });
let tab = null;
const done = async (code) => { await tab?.close(); server.close(); process.exit(code); };
const said = [];
try {
  tab = await openTab(cdpPort);
  await tab.send("Runtime.enable");
  tab.onEvent((m) => {
    if (m.method === "Runtime.consoleAPICalled" && m.params.type === "error") {
      said.push(m.params.args.map((a) => a.value ?? a.description ?? "").join(" "));
    } else if (m.method === "Runtime.exceptionThrown") {
      said.push(`exception: ${m.params.exceptionDetails?.exception?.description
                 ?? m.params.exceptionDetails?.text}`);
    }
  });
  // A small window: the live loop's own frames (before it is held off) are
  // then cheap on a slow card.
  await tab.send("Emulation.setDeviceMetricsOverride",
                 { width: 320, height: 180, deviceScaleFactor: 1, mobile: false });
  await tab.goto(`${server.base}/`);
  const adapter = await requireHardwareAdapter(tab);
  console.log(`# adapter: ${adapter}`);
  await tab.goto(`${server.base}/soar/`);
  await tab.eval(`localStorage.clear();
    localStorage.setItem("soar.mode", "research");
    localStorage.setItem("soar.tutorialDone", "1");
    localStorage.setItem("soar.tutorialResearchDone", "1"); true`);
  await tab.goto(`${server.base}/soar/?demo=${demo}&renderer=witness&witnessFloor=sea`);
  await tab.waitFor(`(() => { const L = document.getElementById("loading");
    if (L.classList.contains("failed") && !L.hidden) throw new Error(L.innerText);
    return window.soar?.scene && L.hidden; })()`, 600000);
  await tab.waitFor(`(() => {
    if (${JSON.stringify(said)}.length) throw new Error("the page said an error");
    return window.soar.renderer.witnessActive; })()`, 600000);
  for (const tier of tiers) {
    await tab.eval(`window.soar.setQualityTier(${JSON.stringify(tier)}); true`);
    await tab.waitFor(`(window.soar.renderer._pendingPipelines?.size ?? 0) === 0`, 300000);
    for (const name of viewNames) for (const settings of sweeps) {
      const v = spec.views[name];
      const rows = await tab.eval(`(async () => {
        const s = window.soar;
        const w = s.renderer.witness;
        const d = s.device;
        const U = await import("${server.base}/soar/uniforms.js");
        const K = await import("${server.base}/soar/constants.js");
        const LM = await import("${server.base}/soar/lightmarch.js");
        const c = s.camera;
        c.position[0] = ${v.position[0]}; c.position[1] = ${v.position[1]};
        c.position[2] = ${v.position[2]};
        c.azimuth = ${v.azimuth}; c.elevation = ${v.elevation};
        s._capturing = true;                     // the live loop stays off
        try {
          await w.gridReady;
          await d.queue.onSubmittedWorkDone();
          const tier = ${JSON.stringify(tier)};
          const preset = { ...K.QUALITY_PRESETS[tier].witness, ...${JSON.stringify(settings)} };
          const scale = ${JSON.stringify(scale)} === null ? preset.renderScale
            : Number(${JSON.stringify(scale)});
          const size = [Math.max(1, Math.round(${W} * scale)),
                        Math.max(1, Math.round(${H} * scale))];
          const march = Object.fromEntries(LM.MARCH_SETTINGS.map((k) => [k, preset[k]]));
          w.setSettings(preset);
          await w.gridReady;
          const look = s._captureLook(tier);
          const base = { ...s._captureViewKwargs(look), outputSize: size,
                         renderSize: size, filterFootprint: 1.0 };
          const median = (ms) => {
            ms.sort((a, b) => a - b);
            return { ms: ms[ms.length >> 1], ms_min: ms[0], ms_max: ms[ms.length - 1] };
          };
          const rows = [];
          const row = (pass, t) => rows.push({
            renderer: "witness-chrome", pass, demo: ${JSON.stringify(demo)}, tier,
            view: ${JSON.stringify(name)}, size, window: [${W}, ${H}],
            divisor: w.tauDivisor, march, set: ${JSON.stringify(settings)},
            bricks: Boolean(w.marcher.field.store.bricks), ...t });
          for (const pass of ${JSON.stringify(passes)}) {
            if (pass === "compute") {
              const ms = [];
              for (let i = 0; i < ${WARMUP + SAMPLES}; i++) {
                const got = await w.marcher.render(
                  { ...base, frameIndex: i },
                  { sub: 1, seed: i, ...march, windSpeed: w.windSpeed,
                    budgetS: 30 });
                if (i >= ${WARMUP}) ms.push(got.seconds * 1000);
              }
              row(pass, median(ms));
              continue;
            }
            if (pass === "bands") {
              // The screen pass cut into bands of BAND_PIXELS pixels
              // (web/soar/bands.js), spread over the picture and as strips
              // of neighbouring rows: each band fenced (its own time), and
              // all of them submitted at once with one fence at the end, as
              // the live loop does (and how long the page took to make
              // them: cpu_ms).
              const BD = await import("${server.base}/soar/bands.js");
              const formats = ["rgba16float", "rgba16float"];
              const targets = formats.map((format) => d.createTexture({
                size, format, usage: GPUTextureUsage.RENDER_ATTACHMENT }));
              const pipeline = await w.pipeline({ toneMap: true, guide: true, formats });
              w.requireSun(base);
              w.prepare(base);
              const attachments = (first) => targets.map((t) => ({
                view: t.createView(), loadOp: first ? "clear" : "load",
                storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 0 } }));
              const spread = BD.pairOrder(size[1]);
              const orders = { spread, strips: spread.map((_, k) => k) };
              const submitBand = (order, from, pairs) => {
                const enc = d.createCommandEncoder();
                const n = Math.min(pairs, order.length - from);
                w.encode(enc, attachments(from === 0), pipeline, n >= order.length ? {}
                  : { band: { width: size[0], runs: BD.bandRuns(order, from, n, size[1]) } });
                d.queue.submit([enc.finish()]);
              };
              let frame = 0;
              const fresh = () => d.queue.writeBuffer(w.frameUniformBuf, 0,
                U.packUniforms(w.sceneState(), { ...base, frameIndex: frame++ }));
              const whole = [];
              for (let i = 0; i < ${WARMUP + SAMPLES}; i++) {
                fresh();
                const t = performance.now();
                submitBand(spread, 0, spread.length);
                await d.queue.onSubmittedWorkDone();
                if (i >= ${WARMUP}) whole.push(performance.now() - t);
              }
              for (const pixels of ${JSON.stringify(bandPixels)}) {
                const pairs = Math.max(1, Math.floor(pixels / (2 * size[0])));
                for (const [name, order] of Object.entries(orders)) {
                  // Each band's own time, twice over; the second is kept.
                  let each = [];
                  for (let i = 0; i < 2; i++) {
                    fresh();
                    each = [];
                    for (let from = 0; from < order.length; from += pairs) {
                      const t = performance.now();
                      submitBand(order, from, pairs);
                      await d.queue.onSubmittedWorkDone();
                      each.push(performance.now() - t);
                    }
                  }
                  const at_once = [], cpu = [];
                  for (let i = 0; i < ${WARMUP + SAMPLES}; i++) {
                    fresh();
                    const t = performance.now();
                    for (let from = 0; from < order.length; from += pairs) {
                      submitBand(order, from, pairs);
                    }
                    const made = performance.now() - t;
                    await d.queue.onSubmittedWorkDone();
                    if (i >= ${WARMUP}) { at_once.push(performance.now() - t); cpu.push(made); }
                  }
                  const sum = each.reduce((a, b) => a + b, 0);
                  const sorted = each.slice().sort((a, b) => a - b);
                  row(pass, { order: name, band_pixels: pairs * 2 * size[0], pairs,
                              bands: each.length, whole_ms: median(whole.slice()).ms,
                              ...median(at_once), cpu_ms: median(cpu).ms,
                              fenced_sum_ms: sum, band_mean_ms: sum / each.length,
                              band_median_ms: sorted[sorted.length >> 1],
                              band_max_ms: sorted[sorted.length - 1] });
                }
              }
              for (const t of targets) t.destroy();
              continue;
            }
            const guide = pass === "screen";
            const usage = GPUTextureUsage.RENDER_ATTACHMENT;
            const formats = guide ? ["rgba16float", "rgba16float"] : ["rgba16float"];
            const targets = formats.map((format) => d.createTexture({ size, format, usage }));
            const pipeline = await w.pipeline({ toneMap: true, guide, formats });
            w.requireSun(base);
            w.prepare(base);
            const ms = [];
            for (let i = 0; i < ${WARMUP + SAMPLES}; i++) {
              const u = U.packUniforms(w.sceneState(), { ...base, frameIndex: i });
              d.queue.writeBuffer(w.frameUniformBuf, 0, u);
              const enc = d.createCommandEncoder();
              const clear = { loadOp: "clear", storeOp: "store",
                              clearValue: { r: 0, g: 0, b: 0, a: 0 } };
              w.encode(enc, targets.map((t) => ({ view: t.createView(), ...clear })),
                       pipeline);
              const t = performance.now();
              d.queue.submit([enc.finish()]);
              await d.queue.onSubmittedWorkDone();
              if (i >= ${WARMUP}) ms.push(performance.now() - t);
            }
            for (const t of targets) t.destroy();
            row(pass, median(ms));
          }
          // A device the driver has taken (a job over its 2 s is enough)
          // answers every call as if it had worked: its times are fiction.
          const lost = await Promise.race([
            d.lost.then((info) => info.reason + ": " + info.message),
            new Promise((ok) => setTimeout(() => ok(null), 100))]);
          if (lost !== null) throw new Error("the device is lost (" + lost + ")");
          return rows;
        } finally {
          s._capturing = false;
        }
      })()`);
      for (const r of rows) {
        r.adapter = adapter;
        const line = JSON.stringify(r);
        console.log(line);
        if (out) appendFileSync(out, line + "\n");
      }
    }
  }
  for (const line of said) console.log(`# page: ${line}`);
  await done(0);
} catch (err) {
  console.error(`chrome_sample: ${err.message}`);
  for (const line of said) console.error(`# page: ${line}`);
  await done(2);
}
