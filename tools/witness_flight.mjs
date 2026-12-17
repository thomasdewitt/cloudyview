// Fly witness on a demo in a real Chrome and report what it does: whether it
// comes up, what the app says, the time of witness's sample on the GPU at the
// window's size, and a picture at rest and one in motion.
//
//   node tools/witness_flight.mjs --web web --demos DIR --demo congestus \
//       [--cdp 9333] [--size 1920x1080] [--floor sea|black] [--tier high] \
//       [--out DIR]
//
// DIR is a demo set (index.json and the demos' folders), served at
// /soar/demos in place of the site's, so a scratch copy whose meta.json
// names a lighting ("lights") flies without touching the site's files.
//
// The sample's time is witness's march alone (lm_screen, one ray a pixel,
// with the motion guide) drawn into an offscreen target of the window's size
// with the live loop held off, each draw fenced by onSubmittedWorkDone: the
// median of SAMPLES draws after WARMUP. Headless Chrome cannot fence a frame
// that touched the canvas, so the live loop's frames are not timed here;
// the live loop's rate over a stretch of flight is printed beside it.
//
// --out writes rest.png (parked for REST_S at --tier) and moving.png (W held
// for MOVE_S, taken while still moving). Exit 0; 1 when witness does not
// come up; 2 when it cannot run.

import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { openTab, requireHardwareAdapter, serveTree } from "./soar_cdp.mjs";

const argv = process.argv.slice(2);
const option = (name, fallback) => {
  const i = argv.indexOf(name);
  return i < 0 ? fallback : argv[i + 1];
};
const webDir = option("--web", "web");
const demosDir = option("--demos", null);
const demo = option("--demo", null);
const cdpPort = option("--cdp", "9333");
const [W, H] = option("--size", "1920x1080").split("x").map(Number);
const floor = option("--floor", "sea");
const tier = option("--tier", "high");
const outDir = option("--out", null);
const WARMUP = 3;
const SAMPLES = 15;
const REST_S = 8;
const MOVE_S = 3;
if (!demosDir || !demo) {
  console.error("usage: node tools/witness_flight.mjs --web web --demos DIR " +
                "--demo ID [--cdp 9333] [--size WxH] [--floor sea|black] " +
                "[--tier high] [--out DIR]");
  process.exit(2);
}
if (outDir) mkdirSync(outDir, { recursive: true });

const sleep = (s) => new Promise((ok) => setTimeout(ok, s * 1000));
const server = await serveTree(webDir, { mounts: { "/soar/demos": demosDir } });
let tab = null;
const done = async (code) => { await tab?.close(); server.close(); process.exit(code); };
const said = [];
try {
  tab = await openTab(cdpPort);
  await tab.send("Runtime.enable");
  tab.onEvent((m) => {
    if (m.method === "Runtime.consoleAPICalled" &&
        ["error", "warning"].includes(m.params.type)) {
      said.push(`console.${m.params.type}: ` +
                m.params.args.map((a) => a.value ?? a.description ?? "").join(" "));
    } else if (m.method === "Runtime.exceptionThrown") {
      said.push(`exception: ${m.params.exceptionDetails?.exception?.description
                 ?? m.params.exceptionDetails?.text}`);
    }
  });
  await tab.send("Emulation.setDeviceMetricsOverride",
                 { width: W, height: H, deviceScaleFactor: 1, mobile: false });
  await tab.goto(`${server.base}/`);
  const adapter = await requireHardwareAdapter(tab);
  console.log(`adapter: ${adapter}; window ${W}x${H}; floor ${floor}`);
  await tab.goto(`${server.base}/soar/`);
  await tab.eval(`localStorage.clear();
    localStorage.setItem("soar.mode", "research");
    localStorage.setItem("soar.tutorialDone", "1");
    localStorage.setItem("soar.tutorialResearchDone", "1"); true`);
  const t0 = performance.now();
  await tab.goto(`${server.base}/soar/?demo=${demo}&renderer=witness&witnessFloor=${floor}`);
  await tab.waitFor(`(() => { const L = document.getElementById("loading");
    if (L.classList.contains("failed") && !L.hidden) throw new Error(L.innerText);
    return window.soar?.scene && L.hidden; })()`, 600000);
  console.log(`loaded in ${((performance.now() - t0) / 1000).toFixed(1)} s`);
  // witness comes up after the field: the lighting is fetched, checked and
  // prepared, or the app says why not and flies glimpse.
  // Where it cannot, the loader logs the error and flies glimpse.
  const firstError = () => said.find((line) => !line.startsWith("console.warning"));
  for (;;) {
    if (await tab.eval(`window.soar.renderer.witnessActive`)) break;
    if (firstError() || performance.now() - t0 > 600000) {
      console.log(`witness did not come up${firstError() ? "" : " in 600 s"}`);
      for (const line of said) console.log(`  ${line}`);
      await done(1);
    }
    await sleep(1);
  }
  console.log(`witness up after ${((performance.now() - t0) / 1000).toFixed(1)} s ` +
              `(${await tab.eval(`window.soar.renderer.rendererKind`)})`);
  await tab.eval(`window.soar.setQualityTier(${JSON.stringify(tier)}); true`);
  await tab.waitFor(`(window.soar.renderer._pendingPipelines?.size ?? 0) === 0`, 300000);

  // At rest: the accumulation and the exposure settle.
  await sleep(REST_S);
  const rest = await tab.eval(`(() => { const s = window.soar;
    return { exposure: s.exposure,
             camera: s.camera.position.map((v) => +v.toFixed(1)),
             azimuth: s.camera.azimuth, elevation: s.camera.elevation }; })()`);
  console.log(`at rest (${tier}): exposure ${rest.exposure.toFixed(3)}; camera ` +
              `${rest.camera.join(", ")} az ${rest.azimuth.toFixed(1)} el ` +
              `${rest.elevation.toFixed(1)}`);
  if (outDir) {
    const shot = await tab.send("Page.captureScreenshot", { format: "png" });
    writeFileSync(join(outDir, "rest.png"), Buffer.from(shot.data, "base64"));
  }

  // In motion: W held. The live loop's rate over the stretch.
  const moving = await tab.eval(`(async () => { const s = window.soar;
    let frames = 0;
    let on = true;
    const count = () => { if (!on) return; frames += 1; requestAnimationFrame(count); };
    requestAnimationFrame(count);
    s.camera.keys.add("w");
    s._wake("witness_flight");
    const t = performance.now();
    await new Promise((ok) => setTimeout(ok, ${MOVE_S * 1000}));
    on = false;
    return { frames, seconds: (performance.now() - t) / 1000 }; })()`);
  if (outDir) {
    const shot = await tab.send("Page.captureScreenshot", { format: "png" });
    writeFileSync(join(outDir, "moving.png"), Buffer.from(shot.data, "base64"));
  }
  await tab.eval(`window.soar.camera.keys.delete("w"); true`);
  console.log(`in motion: ${moving.frames} animation frames in ` +
              `${moving.seconds.toFixed(2)} s (` +
              `${(1000 * moving.seconds / Math.max(moving.frames, 1)).toFixed(1)} ms each)`);

  // witness's sample alone, at the window's size, fenced.
  const timing = await tab.eval(`(async () => {
    const s = window.soar;
    const r = s.renderer;
    const w = r.witness;
    const d = s.device;
    const U = await import("${server.base}/soar/uniforms.js");
    s._capturing = true;                       // the live loop stays off
    try {
      await d.queue.onSubmittedWorkDone();
      const size = [${W}, ${H}];
      const look = s._captureLook(${JSON.stringify(tier)});
      const base = { ...s._captureViewKwargs(look), outputSize: size,
                     renderSize: size, filterFootprint: 1.0 };
      const usage = GPUTextureUsage.RENDER_ATTACHMENT;
      const sample = d.createTexture({ size, format: "rgba16float", usage });
      const guide = d.createTexture({ size, format: "rgba16float", usage });
      const pipeline = await w.pipeline({ toneMap: true, guide: true,
                                          formats: ["rgba16float", "rgba16float"] });
      w.requireSun(base);
      w.prepare(base);
      const ms = [];
      for (let i = 0; i < ${WARMUP + SAMPLES}; i++) {
        const u = U.packUniforms(w.sceneState(), { ...base, frameIndex: i });
        d.queue.writeBuffer(w.frameUniformBuf, 0, u);
        const enc = d.createCommandEncoder();
        const clear = { loadOp: "clear", storeOp: "store",
                        clearValue: { r: 0, g: 0, b: 0, a: 0 } };
        w.encode(enc, [{ view: sample.createView(), ...clear },
                       { view: guide.createView(), ...clear }], pipeline);
        const t = performance.now();
        d.queue.submit([enc.finish()]);
        await d.queue.onSubmittedWorkDone();
        if (i >= ${WARMUP}) ms.push(performance.now() - t);
      }
      sample.destroy();
      guide.destroy();
      ms.sort((a, b) => a - b);
      return { median: ms[ms.length >> 1], low: ms[0], high: ms[ms.length - 1] };
    } finally {
      s._capturing = false;
      s._wake("witness_flight");
    }
  })()`);
  console.log(`witness's sample at ${W}x${H}, 1 ray a pixel, ${tier}'s settings: ` +
              `median ${timing.median.toFixed(1)} ms (${timing.low.toFixed(1)}` +
              `-${timing.high.toFixed(1)} over ${SAMPLES})`);
  for (const line of said) console.log(`  ${line}`);
  await done(0);
} catch (err) {
  console.error(`witness_flight: ${err.message}`);
  for (const line of said) console.error(`  ${line}`);
  await done(err.code ?? 2);
}
