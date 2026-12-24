// The night city from an exact place, both of the camera's positions given, as a
// still and as the held view at each tier: is the sky at the street's end white?
//   node benchmarking/2026-12-23-mac/city_still.mjs --shots DIR [--tiers low,minimal]
//        [--at X,Y,Z] [--surface X,Y] [--look AZ,EL] [--eval JS run once the pose is set]
import { spawn } from "node:child_process";
import { mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { openTab, requireHardwareAdapter, serveTree } from "../../tools/soar_cdp.mjs";
const argv = process.argv.slice(2);
const option = (n, f) => { const i = argv.indexOf(n); return i < 0 ? f : argv[i + 1]; };
const list = (n, f) => option(n, f).split(",").map(Number);
const shots = option("--shots", "temp/city-still"), port = option("--port", "9379"), name = option("--name", "pose");
const at = list("--at", "11854.1,4187.7,1.1"), surface = list("--surface", "24024.0,69072.4"), look = list("--look", "316,-5");
const server = await serveTree(option("--web", "web"), { mounts: { "/soar/demos": "web/soar/demos" } });
const child = spawn("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  ["--headless=new", `--remote-debugging-port=${port}`, `--user-data-dir=${mkdtempSync(join(tmpdir(), "soar-still-"))}`,
   "--no-first-run", "--window-size=1280,720", "about:blank"], { stdio: "ignore" });
const gone = new Promise((ok) => child.once("exit", ok));
let code = 0;
try {
  let tab = null;
  for (let i = 0; i < 80 && !tab; i++) {
    tab = await openTab(port).catch(() => null);
    if (!tab) await new Promise((r) => setTimeout(r, 250));
  }
  await tab.goto(`${server.base}/`);
  await requireHardwareAdapter(tab);
  await tab.eval(`localStorage.setItem("soar.mode", "cyberpunk"); localStorage.setItem("soar.tutorialDone", "1"); true`);
  await tab.goto(`${server.base}/soar/`);
  await tab.waitFor(`!document.getElementById("capability").innerText.startsWith("Checking")`);
  await tab.eval(`document.getElementById("fly-less").click(); true`);
  await tab.waitFor(`(() => { const L = document.getElementById("loading");
    if (L.classList.contains("failed") && !L.hidden) throw new Error(L.innerText);
    const s = window.soar; return s?.scene?.city && L.hidden && !s.renderer.compiling
      && s.frameIndex > 0 && s.renderer.litFor(s._viewKwargs()); })()`, 60000);
  await tab.eval(`(() => { const s = window.soar; if (!s.ui.isOpen) s.pause("main");
    for (const e of document.body.querySelectorAll("*")) if (e.tagName !== "CANVAS" && !e.querySelector("canvas")) e.style.visibility = "hidden";
    return true; })()`);
  mkdirSync(shots, { recursive: true });
  const pose = `const s = window.soar, c = s.camera; c.position = ${JSON.stringify(at)};
    c.surfacePosition = ${JSON.stringify(surface)}; c.azimuth = ${look[0]}; c.elevation = ${look[1]}; ${option("--eval", "")};`;
  for (const tier of option("--tiers", "low").split(",")) {
    const got = await tab.eval(`(async () => { ${pose} s.captureKind = "glimpse"; s.captureStillTier = "${tier}";
      await s.renderImage(); const still = s.still, p = still?.picture;
      const out = { status: still?.status, error: still?.error && String(still.error), exposure: still?.exposure,
        at: [...c.position], surface: [...c.surfacePosition], };
      if (p) { const k = new OffscreenCanvas(p.width, p.height); k.getContext("2d").putImageData(p, 0, 0);
        const b = new Uint8Array(await (await k.convertToBlob({ type: "image/png" })).arrayBuffer());
        let t = ""; for (let i = 0; i < b.length; i += 32768) t += String.fromCharCode(...b.subarray(i, i + 32768)); out.png = btoa(t); }
      return out; })()`, 90000);
    if (got.png) writeFileSync(join(shots, `${name}-still-${tier}.png`), Buffer.from(got.png, "base64"));
    delete got.png; console.log(name, "still", tier, JSON.stringify(got));
    const held = await tab.eval(`(async () => { ${pose} s.setQualityTier("${tier}"); s._wake?.("city_still");
      await new Promise((ok) => setTimeout(ok, 2500));
      return { at: [...c.position], surface: [...c.surfacePosition], camera: (({ exposure, toneMapGamma, toneMapWhitePoint, contrast }) => ({ exposure, toneMapGamma, toneMapWhitePoint, contrast }))(s._viewKwargs()), tier: s.renderer.qualityTier }; })()`);
    const { data } = await tab.send("Page.captureScreenshot", { format: "png" });
    writeFileSync(join(shots, `${name}-held-${tier}.png`), Buffer.from(data, "base64"));
    console.log(name, "held", tier, JSON.stringify(held));
  }
  await tab.close();
} catch (err) { console.error(err.stack); code = 2; } finally { child.kill(); await gone; server.close(); }
process.exit(code);
