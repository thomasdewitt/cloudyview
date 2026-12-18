// What a demo's page holds on the card under witness, as the app made it:
// every createBuffer and createTexture wrapped before the app starts, with
// its label, size and calling code, and marked gone at destroy (or when
// collected). The demo opened in the headed window (port 9334) with auto
// quality on, witness chosen, flown 6 s from the opening, then stopped and
// the grid let fill; then the live objects summed, beside nvidia-smi's
// count for the page.
//   node alloc_demo.mjs DEMO OUT.json
// The window: Chromium started with --ozone-platform=x11 --enable-features=Vulkan
// --use-angle=vulkan --force-device-scale-factor=1 --window-size=1560,1000
// --remote-debugging-port=9334. The demos: the scratch set in
// temp/witness-demos (not in git), served at /soar/demos.
import { execFileSync } from "node:child_process";
import { writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { openTab, requireHardwareAdapter, serveTree } from "../../tools/soar_cdp.mjs";

const REPO = fileURLToPath(new URL("../..", import.meta.url)).replace(/\/$/, "");
const [demo, out] = process.argv.slice(2);
const sleep = (ms) => new Promise((ok) => setTimeout(ok, ms));
const cardMiB = () => Number(execFileSync("nvidia-smi",
  ["--query-gpu=memory.used", "--format=csv,noheader,nounits"], { encoding: "utf8" }).trim());

const WRAP = `(() => {
  const BPT = { r8unorm: 1, r8uint: 1, r8snorm: 1, rg8unorm: 2, r16float: 2, r16uint: 2,
    r16sint: 2, r32float: 4, r32uint: 4, r32sint: 4, rg16float: 4, rgba8unorm: 4,
    "rgba8unorm-srgb": 4, bgra8unorm: 4, "bgra8unorm-srgb": 4, rgb10a2unorm: 4,
    rg11b10ufloat: 4, depth32float: 4, depth24plus: 4, "depth24plus-stencil8": 4,
    rg32float: 8, rg32uint: 8, rgba16float: 8, rgba16uint: 8, rgba32float: 16,
    rgba32uint: 16 };
  const objs = [];
  const where = () => new Error().stack.split("\\n").slice(2).map((s) => s.trim())
    .filter((s) => s.includes("/soar/")).slice(0, 3)
    .map((s) => s.replace(/^at /, "").replace(/\\(?https?:\\/\\/[^/]+\\/soar\\//g, "").replace(/\\)$/, ""))
    .join(" < ");
  const note = (o, rec) => { rec.where = where(); objs.push({ ref: new WeakRef(o), rec }); };
  const cb = GPUDevice.prototype.createBuffer;
  GPUDevice.prototype.createBuffer = function (d) {
    const b = cb.call(this, d);
    note(b, { kind: "buffer", label: d.label ?? "", bytes: d.size });
    return b;
  };
  const ct = GPUDevice.prototype.createTexture;
  GPUDevice.prototype.createTexture = function (d) {
    const t = ct.call(this, d);
    const s = Array.isArray(d.size) ? d.size
      : [d.size.width, d.size.height ?? 1, d.size.depthOrArrayLayers ?? 1];
    const [w, h = 1, z = 1] = s;
    const bpt = BPT[d.format];
    let texels = 0;
    for (let l = 0; l < (d.mipLevelCount ?? 1); l++) {
      texels += Math.max(1, w >> l) * Math.max(1, h >> l)
        * (d.dimension === "3d" ? Math.max(1, z >> l) : z);
    }
    note(t, { kind: "texture", label: d.label ?? "", format: d.format, size: [w, h, z],
              bytes: bpt ? texels * bpt * (d.sampleCount ?? 1) : null });
    return t;
  };
  for (const C of [GPUBuffer, GPUTexture]) {
    const destroy = C.prototype.destroy;
    C.prototype.destroy = function () {
      const o = objs.find((x) => x.ref.deref() === this);
      if (o) o.rec.destroyed = true;
      return destroy.call(this);
    };
  }
  window.__allocs = () => objs.filter((o) => o.ref.deref() && !o.rec.destroyed).map((o) => o.rec);
})();`;

const server = await serveTree(`${REPO}/web`, { mounts: { "/soar/demos": `${REPO}/temp/witness-demos` } });
const tab = await openTab("9334");
const result = { demo };
try {
  await tab.goto(`${server.base}/`);
  result.adapter = await requireHardwareAdapter(tab);
  await sleep(1000);
  result.baselineCardMiB = cardMiB();
  await tab.send("Page.addScriptToEvaluateOnNewDocument", { source: WRAP });
  await tab.goto(`${server.base}/soar/`);
  await tab.eval(`localStorage.clear(); localStorage.setItem("soar.mode", "research");
    localStorage.setItem("soar.tutorialDone", "1"); localStorage.setItem("soar.tutorialResearchDone", "1"); true`);
  await tab.goto(`${server.base}/soar/?demo=${demo}`);
  await tab.waitFor(`(() => { const L = document.getElementById("loading");
    if (L.classList.contains("failed") && !L.hidden) throw new Error(L.innerText);
    return window.soar?.scene && L.hidden; })()`, 900000);
  if (!(await tab.eval(`typeof window.__allocs === "function"`))) throw new Error("the wrapper did not load");
  await tab.eval(`(async () => { const s = window.soar; s.resume?.({ capture: false });
    await s.setRenderer("witness"); return true; })()`, 900000);
  await tab.waitFor(`window.soar.renderer.witnessActive`, 600000);
  await tab.waitFor(`(() => { const s = window.soar; return s._autoTier && !s._probe && !s._confirmTimer; })()`, 120000);
  await tab.eval(`(async () => { const s = window.soar; s.camera.keys.add("w"); s._wake("alloc");
    await new Promise((ok) => setTimeout(ok, 6000)); s.camera.keys.delete("w"); return true; })()`, 60000);
  await sleep(1000);
  await tab.waitFor(`(() => { const w = window.soar.renderer.witness;
    return !window.soar.renderer.witnessGridHeld && !w.gridFilling; })()`, 120000);
  await sleep(2000);
  result.tier = await tab.eval(`window.soar.renderer.qualityTier`);
  result.grid = await tab.eval(`window.soar.renderer.witness.grid`);
  result.canvas = await tab.eval(`(() => { const c = document.querySelector("canvas"); return [c.width, c.height]; })()`);
  result.cardMiB = cardMiB();
  result.cardMiBForPage = result.cardMiB - result.baselineCardMiB;
  result.allocs = await tab.eval(`window.__allocs()`);
  const sum = result.allocs.reduce((a, r) => a + (r.bytes ?? 0), 0);
  result.liveMiB = sum / 2 ** 20;
  result.unsized = result.allocs.filter((r) => r.bytes === null);
  console.log(demo, result.tier, JSON.stringify(result.grid), "card", result.cardMiBForPage,
              "MiB; app's live", result.liveMiB.toFixed(0), "MiB in", result.allocs.length, "objects");
} finally {
  if (out) writeFileSync(out, JSON.stringify(result, null, 1));
  await tab.close(); server.close();
}
