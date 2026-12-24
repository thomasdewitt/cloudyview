// How much light gets through the cloud on each camera ray, averaged over many
// frames, at each of a list of marches: is far cloud as opaque, where it is,
// when read from the coarse copies? The app at --web draws exp(-depth) for a
// colour (its lm_screen's last line changed); through.py scores what this writes.
//   node benchmarking/2026-12-23-mac/through.mjs --demo twpice --web temp/mac-2026-12-23/through --out DIR [--frames 48]
// With --picture the app at --web is the real one and its picture is kept, in
// colour, at a window of 2560 x 1424 (through.py is not for these).
import { spawn } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { openTab, requireHardwareAdapter, serveTree } from "../../tools/soar_cdp.mjs";
const argv = process.argv.slice(2);
const option = (n, f) => { const i = argv.indexOf(n); return i < 0 ? f : argv[i + 1]; };
const picture = argv.includes("--picture"), size = picture ? "2560, 1424" : "1280, 712";
const demo = option("--demo", "twpice"), port = option("--port", "9383"), out = option("--out", "temp/through");
const frames = Number(option("--frames", "48")), views = option("--views", "opening,under").split(",");
// name, lodDegrees, farDegrees, first frame: "ref" and "again" are one march, on other frames.
const MARCHES = [["ref", 0, 0, 0], ["again", 0, 0, 5000], ["low-was", 1.2, 0, 0], ["low", 2.4, 0.4, 0],
                 ["minimal-was", 1.8, 0, 0], ["minimal", 2.4, 0.6, 0]];
const places = JSON.parse(readFileSync("benchmarking/2026-12-17-browser-lighting/tier_views.json"))[demo].views;
const server = await serveTree(option("--web", "web"), { mounts: { "/soar/demos": "web/soar/demos" } });
const child = spawn("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  ["--headless=new", `--remote-debugging-port=${port}`, `--user-data-dir=${mkdtempSync(join(tmpdir(), "soar-through-"))}`,
   "--no-first-run", "about:blank"], { stdio: "ignore" });
const gone = new Promise((ok) => child.once("exit", ok));
let code = 0;
try {
  let tab = null;
  for (let i = 0; i < 80 && !tab; i++) {
    tab = await openTab(port).catch(() => null);
    if (!tab) await new Promise((r) => setTimeout(r, 250));
  }
  await tab.send("Page.enable");
  await tab.send("Page.addScriptToEvaluateOnNewDocument", { source: `{ const P = globalThis.GPUDevice?.prototype, make = P?.createTexture;
    if (P) P.createTexture = function (d) { return make.call(this, { ...d, usage: d.usage | GPUTextureUsage.COPY_SRC }); }; }` });
  await tab.goto(`${server.base}/`);
  await requireHardwareAdapter(tab);
  await tab.eval(`localStorage.setItem("soar.mode", "research"); localStorage.setItem("soar.tutorialDone", "1");
    localStorage.setItem("soar.tutorialResearchDone", "1"); true`);
  await tab.goto(`${server.base}/soar/?demo=${demo}&renderer=glimpse`);
  await tab.waitFor(`(() => { const L = document.getElementById("loading");
    if (L.classList.contains("failed") && !L.hidden) throw new Error(L.innerText);
    return window.soar?.scene && L.hidden && window.soar.renderer.screen; })()`, 120000);
  mkdirSync(out, { recursive: true });
  await tab.eval(`(async () => { const s = window.soar, R = s.renderer, d = s.device, [W, H] = [${size}], channels = ${picture ? 3 : 1};
    s._capturing = true; s.setQualityTier("low"); s.setAutoExposure(false, { byHand: false });
    for (let i = 0; !R.quick.field.far; i++) if (i > 500) throw new Error("no copies"); else await new Promise((ok) => setTimeout(ok, 20));
    await R.screen.gridReady; await R.screen.seaReady;
    const target = d.createTexture({ size: [W, H], format: s.canvasFormat, usage: GPUTextureUsage.RENDER_ATTACHMENT });
    const half = new Float32Array(65536);
    for (let h = 0; h < 65536; h++) { const e = h >> 10 & 31, m = h & 1023, g = h >> 15 ? -1 : 1;
      half[h] = g * (e ? 2 ** (e - 15) * (1 + m / 1024) : 2 ** -14 * m / 1024); }
    window.__through = async (place, lodDegrees, farDegrees, first, frames) => {
      const c = s.camera; for (let a = 0; a < 3; a++) c.position[a] = place.position[a];
      c.azimuth = place.azimuth; c.elevation = place.elevation;
      R.setCameraMoving(true); R.screen.setSettings({ ...R._holdLadder[0].witness, lodDegrees, farDegrees });
      let sum = null, w, h;
      for (let i = 0; i < frames; i++) {
        await R.drawFrame(target.createView(), s.canvasFormat, [W, H], { ...s._viewKwargs(), frameIndex: first + i },
                          { deltaSeconds: 1 / 30, waitForPipeline: true });
        const t = R._targets.sample; w = R._targets.w; h = R._targets.h;
        const row = Math.ceil(w * 8 / 256) * 256, buf = d.createBuffer({ size: row * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const enc = d.createCommandEncoder(); enc.copyTextureToBuffer({ texture: t }, { buffer: buf, bytesPerRow: row }, [w, h]);
        d.queue.submit([enc.finish()]); await buf.mapAsync(GPUMapMode.READ);
        const u = new Uint16Array(buf.getMappedRange()); sum ??= new Float32Array(w * h * channels);
        for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) for (let c = 0; c < channels; c++) {
          sum[(y * w + x) * channels + c] += half[u[(y * row >> 1) + x * 4 + c]]; }
        buf.unmap(); buf.destroy();
      }
      const b = new Uint8Array(sum.map((x) => x / frames).buffer); let bin = "";
      for (let i = 0; i < b.length; i += 32768) bin += String.fromCharCode(...b.subarray(i, i + 32768));
      return { w, h, far: R.screen.farRead, data: btoa(bin) }; };
    return true; })()`, 120000);
  for (const view of views) for (const [name, lod, far, first] of MARCHES) {
    const t = performance.now();
    const got = await tab.eval(`window.__through(${JSON.stringify(places[view])}, ${lod}, ${far}, ${first}, ${frames})`, 300000);
    writeFileSync(join(out, `${demo}-${view}-${name}.f32`), Buffer.from(got.data, "base64"));
    writeFileSync(join(out, "size.json"), JSON.stringify([got.h, got.w]));
    console.log(demo, view, name, `${got.w}x${got.h}`, "copies read:", got.far, `${((performance.now() - t) / 1000).toFixed(1)} s`);
  }
  await tab.close();
} catch (e) { console.error(e.stack); code = 2; } finally { child.kill(); await gone; server.close(); }
process.exit(code);
