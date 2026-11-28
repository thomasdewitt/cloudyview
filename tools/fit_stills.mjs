// THE A/B BRANCH (ab-fitted-lighting): one view of a day demo from the
// browser's own renderer under each setting of the fitted lighting.
//
//   node tools/fit_stills.mjs --save DIR [--demo congestus] [--tier high]
//        [--size 1280x642] [--gain G] [--cdp 9333]
//
// Like tools/pinned_still.mjs (which see for the Chrome it needs): the
// demo's opening view, every input pinned, rendered once with the tuned
// lighting and once for each combination of the fitted one's switches.

import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { openTab, requireHardwareAdapter, serveTree } from "./soar_cdp.mjs";

const argv = process.argv.slice(2);
const option = (name, fallback) => {
  const i = argv.indexOf(name);
  return i < 0 ? fallback : argv[i + 1];
};
const saveDir = option("--save", null);
const demo = option("--demo", "congestus");
const tier = option("--tier", "high");
const [w, h] = option("--size", "1280x642").split("x").map(Number);
// The gain on the fitted and offline lightings; the app's own when absent.
const gain = option("--gain", null);
if (!saveDir) {
  console.error("usage: node tools/fit_stills.mjs --save DIR [--demo ID]");
  process.exit(2);
}
mkdirSync(saveDir, { recursive: true });

const SETTINGS = [
  ["tuned", { mode: 0 }],
  ["tier-1_one-ray", { mode: 1, tier: 1, sun: true, sky: true }],
  ["tier-2_three-rays", { mode: 1, tier: 2, sun: true, sky: true }],
  ["tier-3_ten-rays", { mode: 1, tier: 3, sun: true, sky: true }],
  ["offline-monte-carlo", { mode: 2, sun: true, sky: true }],
];

const web = resolve(dirname(fileURLToPath(import.meta.url)), "..", "web");
const server = await serveTree(web);
let tab = null;
const done = async (code) => { await tab?.close(); server.close(); process.exit(code); };
try {
  tab = await openTab(option("--cdp", "9333"));
  await tab.goto(`${server.base}/`);
  console.log(`adapter: ${await requireHardwareAdapter(tab)}`);
  await tab.goto(`${server.base}/soar/`);
  await tab.eval(`localStorage.clear();
    localStorage.setItem("soar.mode", "research");
    localStorage.setItem("soar.tutorialDone", "1");
    localStorage.setItem("soar.tutorialResearchDone", "1"); true`);
  await tab.goto(`${server.base}/soar/?demo=${demo}`);
  await tab.waitFor(`(() => { const L = document.getElementById("loading");
    if (L.classList.contains("failed") && !L.hidden) throw new Error(L.innerText);
    return window.soar?.scene && L.hidden; })()`, 300000);
  await tab.waitFor(`(window.soar.renderer._pendingPipelines?.size ?? 0) === 0
    && !window.soar.renderer.lightBakePending && window.soar.renderer.fit.loaded`,
    300000);
  for (const [name, patch] of SETTINGS) {
    const r = await tab.eval(`(async () => {
      const s = window.soar;
      let bakeMs = 0;
      const cap = await import("${server.base}/soar/capture.js");
      s._capturing = true;               // the live loop stays off
      try {
        s.renderer.setFit(${JSON.stringify(
          gain === null ? patch : { ...patch, gain: Number(gain) })});
        // A new tier bakes the light cache again; wait for it.
        const t0 = performance.now();
        if (!s.renderer.lightCacheReady && !s.renderer.lightBakePending) {
          s.renderer.startLightBake(s._viewKwargs());
        }
        await s.renderer.finishLightBake();
        await s.device.queue.onSubmittedWorkDone();
        bakeMs = performance.now() - t0;
        const look = s._captureLook(${JSON.stringify(tier)});
        const view = { ...s._captureViewKwargs(look), frameIndex: 0,
                       sceneTime: 0.0 };
        const img = await cap.renderStill(s.device, s.renderer, view,
                                          [${w}, ${h}], ${JSON.stringify(tier)});
        let sum = 0;
        for (let i = 0; i < img.data.length; i += 4) {
          sum += img.data[i] + img.data[i + 1] + img.data[i + 2];
        }
        const canvas = new OffscreenCanvas(img.width, img.height);
        canvas.getContext("2d").putImageData(img, 0, 0);
        const blob = await canvas.convertToBlob({ type: "image/png" });
        const bytes = new Uint8Array(await blob.arrayBuffer());
        let bin = "";
        for (let i = 0; i < bytes.length; i += 0x8000) {
          bin += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
        }
        return { png: btoa(bin),
                 mean: (sum / (img.data.length / 4) / 3).toFixed(2),
                 bakeMs: Math.round(bakeMs),
                 fit: JSON.stringify(s.renderer.fit) };
      } finally { s._capturing = false; }
    })()`);
    console.log(`${name}: mean 8-bit level ${r.mean}, light cache baked ` +
                `in ${r.bakeMs} ms  ${r.fit}`);
    writeFileSync(join(saveDir, `soar_${demo}_${name}.png`),
                  Buffer.from(r.png, "base64"));
  }
  await done(0);
} catch (err) {
  console.error(`fit_stills: ${err.message}`);
  await done(err.code ?? 2);
}
