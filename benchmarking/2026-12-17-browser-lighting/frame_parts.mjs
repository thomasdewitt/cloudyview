// The water view's frame in parts: witness's march alone, the march with the
// motion guide, and the whole frame (drawFrame, into an offscreen target of
// the canvas's format), each fenced by onSubmittedWorkDone on an idle queue.
// And what the flying frame (the live loop, W held) actually wrote into the
// march's parameters: the step (word 11), the ray on's (71), the near march
// (40), the sea (59) and the air (54).
//
// Each view is timed at a field of view of 100 degrees (the app's) and 60
// (Cirrus's time_one.py), from the field's corner (Marigold's water view)
// and its middle (Cirrus's down30). Needs a Chrome with
// --remote-debugging-port=9333 and the card to itself.
//
//   node frame_parts.mjs OUT.json [WxH]
import { writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { openTab, requireHardwareAdapter, serveTree } from "../../tools/soar_cdp.mjs";

// The checkout this file is in; temp/witness-demos is a demo set whose
// congestus names a lighting (not in git).
const REPO = fileURLToPath(new URL("../..", import.meta.url)).replace(/\/$/, "");
const out = process.argv[2];
const [W, H] = (process.argv[3] ?? "1560x888").split("x").map(Number);
const WARMUP = 4, SAMPLES = 15;
const sleep = (s) => new Promise((ok) => setTimeout(ok, s * 1000));

const server = await serveTree(`${REPO}/web`, { mounts: { "/soar/demos": `${REPO}/temp/witness-demos` } });
const tab = await openTab("9333");
const result = { size: [W, H], views: {} };
try {
  await tab.send("Emulation.setDeviceMetricsOverride", { width: W, height: H, deviceScaleFactor: 1, mobile: false });
  await tab.goto(`${server.base}/`);
  result.adapter = await requireHardwareAdapter(tab);
  await tab.goto(`${server.base}/soar/`);
  await tab.eval(`localStorage.clear(); localStorage.setItem("soar.mode", "research");
    localStorage.setItem("soar.tutorialDone", "1"); localStorage.setItem("soar.tutorialResearchDone", "1"); true`);
  await tab.goto(`${server.base}/soar/?demo=congestus&renderer=witness`);
  await tab.waitFor(`(() => { const L = document.getElementById("loading");
    if (L.classList.contains("failed") && !L.hidden) throw new Error(L.innerText);
    return window.soar?.scene && L.hidden && window.soar.renderer.witnessActive; })()`, 600000);
  await tab.eval(`window.soar.setQualityTier("high"); true`);
  await tab.waitFor(`(window.soar.renderer._pendingPipelines?.size ?? 0) === 0`, 300000);
  result.scene = await tab.eval(`(() => { const s = window.soar, sc = s.scene;
    return { bmin: sc.bmin, bmax: sc.bmax, shape: sc.shape, periodic: s.renderer.periodic,
             sun: [s.sunAzimuth, s.sunElevation], opening: [...s.camera.position, s.camera.azimuth, s.camera.elevation],
             wind: s.renderer.witness.windSpeed }; })()`);
  // Every write into the frame's march parameters, as it goes to the GPU.
  await tab.eval(`(() => { const s = window.soar, q = s.device.queue;
    const write = q.writeBuffer.bind(q);
    window.__params = [];
    q.writeBuffer = (buf, off, data, ...rest) => {
      const w = s.renderer.witness;
      if (w && buf === w.paramsBuf) {
        const bytes = ArrayBuffer.isView(data) ? data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength) : data.slice(0);
        const f = new Float32Array(bytes), u = new Uint32Array(bytes);
        window.__params.push({ frame: s.frameIndex, step: f[11], onStep: f[71], near: f[40], sea: u[59], air: u[54],
                               width: u[0], seaDown: [f[68], f[69], f[70]] });
      }
      return write(buf, off, data, ...rest);
    };
    return true; })()`);

  const [x0, y0] = [result.scene.bmin[0], result.scene.bmin[1]];
  const cx = 0.5 * (result.scene.bmin[0] + result.scene.bmax[0]);
  const cy = 0.5 * (result.scene.bmin[1] + result.scene.bmax[1]);
  const views = {
    "water, fov 100": [0, 0, 300, 90, -30, 100],
    "water, fov 60": [0, 0, 300, 90, -30, 60],
    "down30, fov 100": [cx, cy, 300, result.scene.sun[0], -30, 100],
    "down30, fov 60": [cx, cy, 300, result.scene.sun[0], -30, 60],
  };
  for (const [name, [x, y, z, az, el, fov]] of Object.entries(views)) {
    // Fly it: W held for 2 s through the live loop.
    const flown = await tab.eval(`(async () => { const s = window.soar, c = s.camera;
      c.position[0] = ${x}; c.position[1] = ${y}; c.position[2] = ${z};
      c.azimuth = ${az}; c.elevation = ${el}; c.fov = ${fov};
      window.__params.length = 0;
      // The frame writes the march's words only when they change: make the
      // flying frame write them again, and read what it wrote.
      s.renderer.witness._written = { frame: null, meter: null };
      s._wake("frame_parts");
      await new Promise((ok) => setTimeout(ok, 500));
      const f0 = s.frameIndex;
      c.keys.add("w"); s._wake("frame_parts");
      await new Promise((ok) => setTimeout(ok, 2000));
      c.keys.delete("w");
      const r = s.renderer;
      const got = { frames: s.frameIndex - f0, tier: r.qualityTier, renderScale: r.renderScale,
                    spp: r.sppPerFrame, reproject: r.reproject.on, witness: r.witnessActive,
                    settings: r.witness.settings, stepVoxel: r.witness.marcher?.field?.stepVoxel ?? null,
                    moving: r.cameraMoving, params: window.__params.slice(-3),
                    camera: [...c.position, c.azimuth, c.elevation], fov: c.fov };
      s._capturing = true;
      await s.device.queue.onSubmittedWorkDone();
      return got; })()`, 300000);
    // Back where it started, the loop held: time the parts there.
    const timing = await tab.eval(`(async () => {
      const s = window.soar, r = s.renderer, w = r.witness, d = s.device, c = s.camera;
      const U = await import("${server.base}/soar/uniforms.js");
      c.position[0] = ${x}; c.position[1] = ${y}; c.position[2] = ${z};
      c.azimuth = ${az}; c.elevation = ${el}; c.fov = ${fov};
      const size = [${W}, ${H}];
      const render = [Math.round(${W} * r.renderScale), Math.round(${H} * r.renderScale)];
      const usage = GPUTextureUsage.RENDER_ATTACHMENT;
      const sample = d.createTexture({ size: render, format: "rgba16float", usage });
      const guide = d.createTexture({ size: render, format: "rgba16float", usage });
      const clear = { loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 0 } };
      const fenced = async (fn) => {
        const ms = [];
        for (let i = 0; i < ${WARMUP + SAMPLES}; i++) {
          await d.queue.onSubmittedWorkDone();
          const t = performance.now();
          await fn(i);
          await d.queue.onSubmittedWorkDone();
          if (i >= ${WARMUP}) ms.push(performance.now() - t);
        }
        ms.sort((a, b) => a - b);
        return { median: ms[ms.length >> 1], low: ms[0], high: ms[ms.length - 1] };
      };
      const kw = s._viewKwargs();
      const base = { ...kw, outputSize: size, renderSize: render, filterFootprint: 1.0 };
      w.prepare(base);
      const march = async (withGuide) => {
        const pipeline = await w.pipeline({ toneMap: true, guide: withGuide,
          formats: withGuide ? ["rgba16float", "rgba16float"] : ["rgba16float"] });
        return fenced((i) => {
          d.queue.writeBuffer(w.frameUniformBuf, 0, U.packUniforms(w.sceneState(), { ...base, frameIndex: 1000 + i }));
          const enc = d.createCommandEncoder();
          w.encode(enc, withGuide ? [{ view: sample.createView(), ...clear }, { view: guide.createView(), ...clear }]
                                  : [{ view: sample.createView(), ...clear }], pipeline);
          d.queue.submit([enc.finish()]);
        });
      };
      const alone = await march(false);
      const withGuide = await march(true);
      // The whole frame, flying: drawFrame as the live loop calls it, into
      // an offscreen target, the camera moved 3 m a frame along its heading.
      const target = d.createTexture({ size, format: s.canvasFormat, usage });
      const view = target.createView();
      const rad = Math.PI / 180;
      const frame = await fenced(async (i) => {
        c.position[0] += 3 * Math.cos(c.elevation * rad) * Math.sin(c.azimuth * rad);
        c.position[1] += 3 * Math.cos(c.elevation * rad) * Math.cos(c.azimuth * rad);
        r.setCameraMoving(true);
        const ok = await r.drawFrame(view, s.canvasFormat, size, { ...s._viewKwargs(), frameIndex: 2000 + i },
                                     { deltaSeconds: 1 / 30, waitForPipeline: true, lens: null, liveSteam: true });
        if (!ok) throw new Error("drawFrame did not march");
      });
      const params = window.__params.slice(-1)[0];
      sample.destroy(); guide.destroy(); target.destroy();
      s._capturing = false;
      r.setCameraMoving(false);
      s._wake("frame_parts");
      return { alone, withGuide, frame, render, params, history: r.reproject.on && r._history?.valid };
    })()`, 600000);
    result.views[name] = { flown, timing };
    const f = (t) => `${t.median.toFixed(1)} ms (${t.low.toFixed(1)}-${t.high.toFixed(1)})`;
    console.log(`${name}: flown ${flown.frames} frames at ${flown.tier} x${flown.renderScale}, fov ${flown.fov}, reproject ${flown.reproject}, ` +
                `settings ${JSON.stringify(flown.settings)}`);
    console.log(`  params the flying frame wrote (${flown.params.length} writes): ${JSON.stringify(flown.params.slice(-1)[0])}`);
    console.log(`  march alone ${f(timing.alone)}; with the guide ${f(timing.withGuide)}; whole frame ${f(timing.frame)} ` +
                `at render ${timing.render.join("x")}`);
  }
} finally {
  if (out) writeFileSync(out, JSON.stringify(result, null, 1));
  await tab.close(); server.close();
}
