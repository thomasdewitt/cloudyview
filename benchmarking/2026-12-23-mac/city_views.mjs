// The night city from set views on the Mac, each held for a moment at each
// tier and saved without the interface: is the picture the Fedora's?
//   node benchmarking/2026-12-23-mac/city_views.mjs --shots DIR [--city fly-less]
//        [--tiers low,high] [--views opening,street,horizon] [--profile DIR]
// The view "flown" is the opening after --flight seconds of W (7).
import { spawn } from "node:child_process";
import { mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { openTab, requireHardwareAdapter, serveTree } from "../../tools/soar_cdp.mjs";
const argv = process.argv.slice(2);
const option = (n, f) => { const i = argv.indexOf(n); return i < 0 ? f : argv[i + 1]; };
const shots = option("--shots", "temp/city-views"), city = option("--city", "fly-less");
const tiers = option("--tiers", "low,high").split(","), port = option("--port", "9372");
const flight = Number(option("--flight", "7")), dpr = Number(option("--dpr", "1"));
const moving = argv.includes("--moving");   // the camera sways 5 cm a frame, so it is drawn as in flight
const names = option("--views", "opening,street,horizon").split(",");
// Of the box, x and y as shares of it, z in metres (2026-12-23-one-march/city_cost.mjs).
const VIEWS = { opening: null, flown: null, aerial: { at: [0.50, 0.50, 3300], azimuth: 45, elevation: -28 },
  base: { at: [0.35, 0.35, 900], azimuth: 30, elevation: -8 },
  street: { at: [0.60, 0.50, 60], azimuth: 265, elevation: 25 },
  horizon: { at: [0.80, 0.72, 1600], azimuth: 227, elevation: -4 } };
// --at X,Y,Z,AZIMUTH,ELEVATION is one more view, "at", in metres and degrees.
const at = option("--at", null)?.split(",").map(Number);
if (at) { VIEWS.at = { metres: at.slice(0, 3), azimuth: at[3], elevation: at[4] }; names.splice(0, names.length, "at"); }
const profile = option("--profile", null) ?? mkdtempSync(join(tmpdir(), "soar-mac-"));
const server = await serveTree("web");
const child = spawn("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  ["--headless=new", `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`,
   "--no-first-run", "--window-size=1280,720", "about:blank"], { stdio: "ignore" });
const gone = new Promise((ok) => child.once("exit", ok));
let code = 0;
try {
  let tab = null;
  for (let i = 0; i < 80 && !tab; i++) {
    tab = await openTab(port).catch(() => null);
    if (!tab) await new Promise((r) => setTimeout(r, 250));
  }
  if (dpr !== 1) await tab.send("Emulation.setDeviceMetricsOverride", { width: 1280, height: 713, deviceScaleFactor: dpr, mobile: false });
  await tab.goto(`${server.base}/`);
  await requireHardwareAdapter(tab);
  await tab.eval(`localStorage.setItem("soar.mode", "cyberpunk"); localStorage.setItem("soar.tutorialDone", "1"); true`);
  await tab.goto(`${server.base}/soar/`);
  await tab.waitFor(`!document.getElementById("capability").innerText.startsWith("Checking")`);
  await tab.eval(`document.getElementById("${city}").click(); true`);
  await tab.waitFor(`(() => { const L = document.getElementById("loading");
    if (L.classList.contains("failed") && !L.hidden) throw new Error(L.innerText);
    const s = window.soar; return s?.scene?.city && L.hidden && !s.renderer.compiling
      && s.frameIndex > 0 && s.renderer.litFor(s._viewKwargs()); })()`, 120000);
  await tab.eval(`(() => { const s = window.soar, c = s.camera; if (s.ui.isOpen) s.resume({ capture: false });
    window.__home = { position: [...c.position], azimuth: c.azimuth, elevation: c.elevation };
    for (const e of document.body.querySelectorAll("*")) if (e.tagName !== "CANVAS" && !e.querySelector("canvas")) e.style.visibility = "hidden";
    return true; })()`);
  mkdirSync(shots, { recursive: true });
  for (const name of names) for (const tier of tiers) {
    const state = await tab.eval(`(async () => { const s = window.soar, c = s.camera, v = ${JSON.stringify(VIEWS[name])};
      const { bmin, bmax } = s.scene, h = window.__home;
      if ("${name}" === "flown" && !window.__flown) {
        for (let a = 0; a < 3; a++) c.position[a] = h.position[a];
        c.azimuth = h.azimuth; c.elevation = h.elevation;
        c.keys.add("w"); s._wake("city_views"); await new Promise((ok) => setTimeout(ok, ${flight * 1000})); c.keys.delete("w");
        window.__flown = { position: [...c.position], azimuth: c.azimuth, elevation: c.elevation };
      }
      if ("${name}" === "flown") Object.assign(h, window.__flown);
      const p = v?.metres ? v.metres : v ? v.at.map((x, a) => a === 2 ? x : bmin[a] + x * (bmax[a] - bmin[a])) : h.position;
      s.setQualityTier("${tier}");
      for (let a = 0; a < 3; a++) c.position[a] = p[a];
      c.azimuth = (v ?? h).azimuth; c.elevation = (v ?? h).elevation; if (!v?.metres) c._resyncSurface?.(); s._wake("city_views");
      window.__sway = ${moving};
      const at = [...c.position]; let n = 0;
      const sway = () => { if (!window.__sway) return; c.position[0] = at[0] + 0.05 * (n++ % 2); s._wake("sway"); requestAnimationFrame(sway); };
      sway();
      await new Promise((ok) => setTimeout(ok, ${moving} ? 1500 : 2500));
      return { at: c.position.map((x) => Math.round(x * 10) / 10), az: c.azimuth, el: c.elevation, exposure: s.exposure ?? s.look?.exposure ?? null, drawn: s._viewKwargs().exposure, auto: s.autoExposure ?? null,
               tier: s.renderer.qualityTier, canvas: [s.canvas.width, s.canvas.height] }; })()`);
    const { data } = await tab.send("Page.captureScreenshot", { format: "png" });
    await tab.eval(`window.__sway = false; true`);
    writeFileSync(join(shots, `${name}-${tier}${moving ? "-moving" : ""}.png`), Buffer.from(data, "base64"));
    console.log(name, tier, JSON.stringify(state));
  }
  await tab.close();
} catch (err) { console.error(err.stack); code = 2; } finally { child.kill(); await gone; server.close(); }
process.exit(code);
