// Fly witness on a demo in a real Chrome and report what it does: whether it
// comes up, what the app says, the time of witness's sample on the GPU at the
// window's size, and a picture at rest and one in motion.
//
//   node tools/witness_flight.mjs --web web --demos DIR --demo congestus \
//       [--cdp 9333] [--size 1920x1080] [--floor sea|black] [--tier high] \
//       [--camera X,Y,Z,AZIMUTH,ELEVATION] [--sun AZIMUTH,ELEVATION] [--retile]
//       [--stills] [--ice] [--out DIR]
//
// DIR is a demo set (index.json and the demos' folders), served at
// /soar/demos in place of the site's, so a scratch copy whose meta.json
// names a lighting ("lights") flies without touching the site's files.
//
// The sample's time is witness's march alone (lm_screen, one ray a pixel,
// with the motion guide) drawn into an offscreen target of the window's size
// with the live loop held off, each draw fenced by onSubmittedWorkDone: the
// median of SAMPLES draws after WARMUP. Headless Chrome cannot fence a frame
// that touched the canvas, so the live loop's frames are not timed here.
// Nor does headless Chrome hold the live loop back to the GPU's pace, as a
// window's swap chain does: headless, the loop submits a frame each
// animation frame and the GPU falls behind (on congestus over the water,
// 97 s behind after 7 minutes). In a window the backlog does not happen (a
// headed Chromium at 1560x888, high: a fence takes 2 to 3 frames; the
// opening view flies at 34 frames a second, the water at 7.8), so soar needs
// no cap of its own on the frames in flight. The loop's counts printed
// beside the timing here (frames submitted while moving, samples a pixel at
// rest) are headless Chrome's, not the GPU's, and the moving picture shows
// less motion a frame than a window would; the pictures are read from the
// canvas, which waits for the GPU to reach the frame.
//
// --sun changes witness's sun on the sun screen (viewer/sunscreen.js) before
// the flight, as a hand would: a computation of the photon density for that
// sun is started and cancelled part-way, which must put back the sun and
// the lighting there were, then one runs to the end, timed (the walk alone,
// and all of it up to witness drawing with the new lighting).
//
// --retile switches the tiling under witness from the menu, as a hand would:
// the sun screen must open with the field tiled the other way and the panel
// saying why; Cancel must put back the tiling, witness and its lighting;
// then the photon density for the other tiling is computed, and witness must
// draw with a lighting for the field as it now tiles (after --sun, if both).
//
// --stills saves two stills from the capture panel while witness flies, as
// its Save does: witness's (STILL_RAYS rays per pixel, the near march) and
// glimpse's (the panel's tier). Each must leave witness flying, and its
// PNG's metadata must name the march that made it; with --out both PNGs are
// written there.
//
// --ice presses I under witness, which must refuse it in a line, then under
// glimpse, which must draw the false colour with the readout; then picks
// witness on the lighting screen, which must turn ice detection off. The
// demo must have ice.
//
// --camera puts the camera there (m, degrees) before anything is measured;
// else the demo's opening view. --out writes rest.png (parked for REST_S at
// --tier) and moving.png (W held for MOVE_S, taken while still moving): the
// canvas as drawn, read in the page (headless Chrome's own screenshot does
// not see a WebGPU canvas). Exit 0; 1 when witness does not come up; 2 when
// it cannot run.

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
const cameraAt = option("--camera", null)?.split(",").map(Number) ?? null;
const sunTo = option("--sun", null)?.split(",").map(Number) ?? null;
const retile = argv.includes("--retile");
const stills = argv.includes("--stills");
const iceCheck = argv.includes("--ice");
const STILL_RAYS = 4;
// The witness still's march toward the sun before the grid: not the
// default (0), so the metadata shows the panel's choice reached the march.
const STILL_NEAR = 4;
const STILL_SIZE = [1280, 720];
const CANCEL_AT = 0.25;
const WARMUP = 3;
const SAMPLES = 15;
const REST_S = 8;
const MOVE_S = 3;
if (!demosDir || !demo) {
  console.error("usage: node tools/witness_flight.mjs --web web --demos DIR " +
                "--demo ID [--cdp 9333] [--size WxH] [--floor sea|black] " +
                "[--tier high] [--camera X,Y,Z,AZ,EL] [--sun AZ,EL] [--retile] " +
                "[--stills] [--ice] [--out DIR]");
  process.exit(2);
}
if (outDir) mkdirSync(outDir, { recursive: true });

const sleep = (s) => new Promise((ok) => setTimeout(ok, s * 1000));
// The canvas as last drawn, read right after a frame.
const canvasPng = async () => Buffer.from((await tab.eval(`(async () => {
  await new Promise((ok) => requestAnimationFrame(ok));
  return document.querySelector("canvas").toDataURL("image/png"); })()`))
  .split(",")[1], "base64");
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
  // Auto quality probes witness as glimpse, by witness's own cost ratios;
  // headless, by the frames' cadence (the queue clock is refused there).
  const auto = await tab.eval(`(() => { const s = window.soar;
    return { on: s._autoTier, tier: s.renderer.qualityTier, probing: !!s._probe,
             said: document.getElementById("toast")?.textContent ?? "" }; })()`);
  console.log(`auto quality gave witness ${auto.tier}` +
              `${auto.probing ? ", and is probing it" : ""}: "${auto.said}"`);
  await tab.eval(`window.soar.setQualityTier(${JSON.stringify(tier)}); true`);
  // The other tiling's sun screen opens once glimpse can draw it, so what
  // opens it is followed by this wait.
  await tab.eval(`window.__sunScreenOpen = async () => {
    const s = window.soar, t = performance.now();
    while (s.ui.panel !== "witnessSun") {
      if (performance.now() - t > 120000) throw new Error("the sun screen did not open");
      await new Promise((ok) => setTimeout(ok, 20));
    }
  }; true`);
  if (sunTo) {
    const [az, el] = sunTo;
    // The Compute line's note and where the panel sits, as drawn.
    const SCREEN_NOW = `(() => {
      const s = window.soar;
      const line = [...s.ui.menu.querySelectorAll("button.item")].find(
        (b) => b.firstChild?.textContent === "Compute photon density for this sun");
      const r = s.ui.menu.getBoundingClientRect();
      return { note: line?.querySelector(".note")?.textContent ?? null,
               box: [r.left, r.top, r.right, r.bottom].map(Math.round),
               page: [innerWidth, innerHeight] };
    })()`;
    const cancelled = await tab.eval(`(async () => {
      const s = window.soar;
      const before = { kind: s.renderer.rendererKind, azimuth: s.sunAzimuth,
                       elevation: s.sunElevation, screen: s.renderer.witness };
      s.pause("main");
      s.openSunScreen();
      await window.__sunScreenOpen();
      if (s.renderer.rendererKind !== before.kind || s.ui.panel !== "witnessSun") {
        throw new Error("the sun screen did not open over the picture as it was");
      }
      window.__firstScreen = ${SCREEN_NOW};
      s.setSun({ azimuth: ${az}, elevation: ${el} });
      const running = s.computeSunLighting();
      for (;;) {
        const c = s.sunScreen?.computing;
        if (!c) throw new Error("the computation ended before it was cancelled: " +
                                (s.sunScreen?.error ?? "no error"));
        if (c.stage === "Computing photon density" && c.share >= ${CANCEL_AT}) break;
        await new Promise((ok) => setTimeout(ok, 50));
      }
      window.__computingScreen = ${SCREEN_NOW};
      const share = s.sunScreen.computing.share;
      s.ui.open("main");                      // leaving the screen cancels
      await running;
      const back = s.sunScreen === null && s.renderer.rendererKind === before.kind &&
        s.sunAzimuth === before.azimuth && s.sunElevation === before.elevation &&
        s.renderer.witness === before.screen;
      if (!back) {
        throw new Error("cancelling did not put back the sun and the lighting: " +
          JSON.stringify({ kind: s.renderer.rendererKind, azimuth: s.sunAzimuth,
                           elevation: s.sunElevation,
                           same: s.renderer.witness === before.screen }));
      }
      return share;
    })()`, 900000);
    console.log(`sun screen: cancelled at ${(100 * cancelled).toFixed(0)}% of the ` +
                "photons; the sun and the lighting were put back");
    const first = await tab.eval(`window.__firstScreen`);
    const computing = await tab.eval(`window.__computingScreen`);
    const covers = (b) => ((b.box[2] - b.box[0]) / b.page[0] * 100).toFixed(0);
    console.log(`sun screen: panel at ${JSON.stringify(first.box)} of ` +
                `${first.page.join("x")} (${covers(first)}% of the width), and at ` +
                `${JSON.stringify(computing.box)} computing (${covers(computing)}%)`);
    console.log(`sun screen: before any computation the Compute line says ` +
                `"${first.note}"`);
    if (/about/.test(first.note ?? "about")) {
      console.log("the Compute line says a time before one is known");
      await done(1);
    }
    const made = await tab.eval(`(async () => {
      const s = window.soar;
      s.openSunScreen();
      await window.__sunScreenOpen();
      s.setSun({ azimuth: ${az}, elevation: ${el} });
      const t = performance.now();
      await s.computeSunLighting();
      const seconds = (performance.now() - t) / 1000;
      if (s.sunScreen) throw new Error(s.sunScreen.error ?? "the sun screen is still open");
      const w = s.renderer.witness;
      if (!s.renderer.witnessActive || w.sunAzimuth !== ${az} || w.sunElevation !== ${el}) {
        throw new Error("witness is not drawing with the new lighting");
      }
      // The next sun's Compute line, now that this machine's time is known.
      s.openSunScreen();
      await window.__sunScreenOpen();
      const next = ${SCREEN_NOW}.note;
      s.ui.open("main");
      s.resume({ capture: false });
      const L = s.lastLighting;
      return { seconds, walk: L.walkSeconds, photons: L.photons,
               cut: L.stats.cut, violations: L.stats.violations,
               dispatches: L.stats.dispatches, next };
    })()`, 1800000);
    console.log(`sun screen: photon density for the sun at ${az}, ${el} ` +
                `(${made.photons.toLocaleString("en-US")} photons, ${made.cut} cut ` +
                `short, ${made.dispatches} dispatches): the walk ${made.walk.toFixed(1)} s, ` +
                `${made.seconds.toFixed(1)} s until witness drew with it`);
    console.log(`sun screen: after it the Compute line says "${made.next}"`);
    if (!/about/.test(made.next ?? "")) {
      console.log("the Compute line does not say the wait after a computation");
      await done(1);
    }
  }
  if (retile) {
    // The menu's row, clicked: from the pause menu, as a hand reaches it.
    const ROW = `[...window.soar.ui.menu.querySelectorAll("button.item")].find(
      (b) => b.firstChild?.textContent.startsWith("Periodic domain"))`;
    const cancelled = await tab.eval(`(async () => {
      const s = window.soar;
      const before = { periodic: s.renderer.periodic, screen: s.renderer.witness,
                       kind: s.renderer.rendererKind };
      s.pause("main");
      ${ROW}.click();
      await window.__sunScreenOpen();
      const opened = { panel: s.ui.panel, kind: s.renderer.rendererKind,
                       periodic: s.renderer.periodic,
                       note: s.sunScreenTilingNote(),
                       readyMade: [...s.ui.menu.querySelectorAll("h3")]
                         .some((h) => h.textContent === "Ready-made"),
                       cancel: [...s.ui.menu.querySelectorAll("button.item")]
                         .find((b) => b.firstChild?.textContent === "Cancel")
                         ?.querySelector(".note")?.textContent };
      s.ui.open("main");                      // leaving the screen cancels
      const back = { periodic: s.renderer.periodic, kind: s.renderer.rendererKind,
                     same: s.renderer.witness === before.screen };
      return { before: { periodic: before.periodic, kind: before.kind }, opened, back };
    })()`);
    const o = cancelled.opened;
    console.log(`retile: the switch under witness opened ${o.panel} with glimpse ` +
                `drawing ${o.kind === "glimpse"}, the field ` +
                `${o.periodic ? "tiled" : "untiled"} (was ` +
                `${cancelled.before.periodic ? "tiled" : "untiled"}); ready-made ` +
                `offered ${o.readyMade}`);
    console.log(`retile: the panel says "${o.note}"; Cancel: "${o.cancel}"`);
    const b = cancelled.back;
    if (o.panel !== "witnessSun" || o.kind !== "glimpse" ||
        o.periodic === cancelled.before.periodic || !o.note || o.readyMade ||
        b.periodic !== cancelled.before.periodic || b.kind !== "witness" || !b.same) {
      console.log(`retile: wrong: ${JSON.stringify(cancelled)}`);
      await done(1);
    }
    console.log("retile: Cancel put back the tiling, witness and its lighting");
    const made = await tab.eval(`(async () => {
      const s = window.soar;
      const was = s.renderer.periodic;
      ${ROW}.click();
      await window.__sunScreenOpen();
      const t = performance.now();
      await s.computeSunLighting();
      const seconds = (performance.now() - t) / 1000;
      if (s.sunScreen) throw new Error(s.sunScreen.error ?? "the sun screen is still open");
      const w = s.renderer.witness;
      const got = { was, periodic: s.renderer.periodic, witness: s.renderer.witnessActive,
                    lit: w.periodic, margin: w.light.margin, seconds,
                    walk: s.lastLighting.walkSeconds };
      s.resume({ capture: false });
      return got;
    })()`, 1800000);
    console.log(`retile: computed for the field ${made.periodic ? "tiled" : "untiled"}: ` +
                `witness ${made.witness ? "draws" : "does not draw"} with a lighting ` +
                `for it ${made.lit ? "tiled" : "untiled"}, margin ${made.margin} m; ` +
                `the walk ${made.walk.toFixed(1)} s, ${made.seconds.toFixed(1)} s in all`);
    if (made.periodic === made.was || !made.witness || made.lit !== made.periodic) {
      console.log(`retile: wrong: ${JSON.stringify(made)}`);
      await done(1);
    }
  }
  if (cameraAt) {
    const [x, y, z, az, el] = cameraAt;
    await tab.eval(`(() => { const c = window.soar.camera;
      c.position[0] = ${x}; c.position[1] = ${y}; c.position[2] = ${z};
      c.azimuth = ${az}; c.elevation = ${el};
      window.soar._wake("witness_flight"); return true; })()`);
  }
  await tab.waitFor(`(window.soar.renderer._pendingPipelines?.size ?? 0) === 0`, 300000);

  if (iceCheck) {
    const got = await tab.eval(`(async () => {
      const s = window.soar;
      const toast = () => document.getElementById("toast").textContent;
      const until = async (ok, what) => {
        const t = performance.now();
        while (!ok()) {
          if (performance.now() - t > 120000) throw new Error("waiting for " + what + "; " + toast());
          await new Promise((r) => setTimeout(r, 50));
        }
      };
      const key = (k) => document.dispatchEvent(new KeyboardEvent("keydown", { key: k }));
      const state = () => ({ kind: s.renderer.rendererKind, ice: s.iceModeOn,
                             drawn: s.renderer.iceModeActive, said: toast() });
      if (s.ui.isOpen) s.resume({ capture: false });   // keys reach the flight
      const out = { start: state() };
      key("i");                                // glimpse's: refused here
      out.refused = state();
      s.openSunScreen();
      await s.pickRenderer("glimpse");
      s.resume({ capture: false });
      key("i");
      await until(() => s.iceModeOn, "ice detection on");
      out.on = state();
      await new Promise((r) => setTimeout(r, 1500));
      const c = document.querySelector("canvas");
      out.picture = c.toDataURL("image/png");
      s.pause("main");
      document.querySelector('#menu [data-menu-key="sun"]').click();
      [...document.querySelectorAll("#menu .model button")]
        .find((b) => b.textContent === "Witness").click();
      await until(() => s.renderer.rendererKind === "witness" && /set to Witness/.test(toast()),
                  "witness after the lighting screen's button");
      out.witness = state();
      s.resume({ capture: false });
      return out;
    })()`, 300000);
    const line = (name, st) => console.log(`ice ${name}: drawing ${st.kind}, ice ${st.ice}, ` +
      `false colour ${st.drawn}; "${st.said.replace(/\n+/g, " / ")}"`);
    line("at start", got.start);
    line("after I under witness", got.refused);
    line("after I under glimpse", got.on);
    line("back under witness", got.witness);
    if (outDir) {
      mkdirSync(outDir, { recursive: true });
      writeFileSync(join(outDir, "ice.png"),
                    Buffer.from(got.picture.split(",")[1], "base64"));
    }
    const ok = got.start.kind === "witness" && !got.start.ice &&
      got.refused.kind === "witness" && !got.refused.ice &&
      /requires the Glimpse lighting model/.test(got.refused.said) &&
      got.on.kind === "glimpse" && got.on.ice && got.on.drawn &&
      got.witness.kind === "witness" && !got.witness.ice && !got.witness.drawn;
    if (!ok) {
      console.log("ice: wrong");
      await done(1);
    }
  }

  if (stills) {
    for (const kind of ["witness", "glimpse"]) {
      const got = await tab.eval(`(async () => {
        const s = window.soar;
        const blobs = [];
        const make = URL.createObjectURL;
        const nearBefore = s.witnessStillNear;
        URL.createObjectURL = (b) => { blobs.push(b); return make.call(URL, b); };
        try {
          s.captureRenderer = ${JSON.stringify(kind)};
          s.witnessStillRays = ${STILL_RAYS};
          s.witnessStillNear = ${STILL_NEAR};
          s.captureSize = ${JSON.stringify(STILL_SIZE)};
          s.pause("capture");
          const chips = [...s.ui.menu.querySelectorAll(".segmented button")];
          const chip = (label) => chips.find((b) => b.textContent === label);
          const panel = { on: chips.filter((b) => b.classList.contains("on"))
                                   .map((b) => b.textContent),
                          witnessDisabled: chip("Witness")?.disabled ?? null,
                          rays: chip("${STILL_RAYS}") !== undefined };
          const t = performance.now();
          await s.saveScreenshot();
          const seconds = (performance.now() - t) / 1000;
          const said = document.getElementById("toast").textContent;
          s.resume({ capture: false });
          const png = blobs.at(-1);
          if (!png) throw new Error("no PNG was made: " + said);
          const bytes = new Uint8Array(await png.arrayBuffer());
          const text = new TextDecoder("latin1").decode(bytes);
          const at = text.indexOf("{", text.indexOf("cloudyview.render.v1") - 20);
          let meta = null;
          for (let end = text.indexOf("}", at); end > 0; end = text.indexOf("}", end + 1)) {
            try { meta = JSON.parse(text.slice(at, end + 1)); break; } catch { /* longer */ }
          }
          let b64 = "";
          for (let i = 0; i < bytes.length; i += 0x8000) {
            b64 += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
          }
          return { panel, seconds, flying: s.renderer.rendererKind,
                   said, march: meta?.render?.march ?? null, witness: meta?.witness ?? null,
                   command: meta?.reproduction_command ?? null, png: btoa(b64) };
        } finally {
          URL.createObjectURL = make;
          s.captureRenderer = null;
          s.witnessStillNear = nearBefore;
        }
      })()`, 1800000);
      console.log(`still (${kind}): the panel's chips on ${JSON.stringify(got.panel.on)}, ` +
                  `witness disabled ${got.panel.witnessDisabled}, rays row ${got.panel.rays}; ` +
                  `"${got.said}" in ${got.seconds.toFixed(1)} s; flying ${got.flying} after; ` +
                  `metadata march ${got.march}` +
                  (got.witness ? `, ${got.witness.rays_per_pixel} rays, near ` +
                                 `${got.witness.near_voxels}, grid /${got.witness.tau_divisor}, floor ` +
                                 `${JSON.stringify(got.witness.floor)}` : "") +
                  `, command ${got.command ? "given" : "none"}`);
      const ok = got.flying === "witness" && got.march === kind &&
        got.panel.on.includes(kind === "witness" ? "Witness" : "Glimpse") && (kind === "witness"
          ? got.witness?.rays_per_pixel === STILL_RAYS && got.panel.rays && !got.command &&
            got.witness.near_voxels === STILL_NEAR && [1, 2, 4].includes(got.witness.tau_divisor)
          : got.witness === null && Boolean(got.command));
      if (outDir) {
        mkdirSync(outDir, { recursive: true });
        writeFileSync(join(outDir, `still-${kind}.png`), Buffer.from(got.png, "base64"));
      }
      if (!ok) {
        console.log(`still (${kind}): wrong`);
        await done(1);
      }
    }
  }

  // At rest: the accumulation and the exposure settle.
  await sleep(REST_S);
  const rest = await tab.eval(`(() => { const s = window.soar;
    return { exposure: s.exposure, spp: s.renderer.accumCount,
             camera: s.camera.position.map((v) => +v.toFixed(1)),
             azimuth: s.camera.azimuth, elevation: s.camera.elevation }; })()`);
  console.log(`at rest (${tier}): ${rest.spp} samples a pixel submitted in ${REST_S} s; ` +
              `exposure ${rest.exposure.toFixed(3)}; camera ` +
              `${rest.camera.join(", ")} az ${rest.azimuth.toFixed(1)} el ` +
              `${rest.elevation.toFixed(1)}`);
  if (outDir) writeFileSync(join(outDir, "rest.png"), await canvasPng());

  // In motion: W held. The live loop's rate over the stretch.
  const moving = await tab.eval(`(async () => { const s = window.soar;
    s.camera.keys.add("w");
    s._wake("witness_flight");
    const f0 = s.frameIndex;
    const t = performance.now();
    await new Promise((ok) => setTimeout(ok, ${MOVE_S * 1000}));
    return { frames: s.frameIndex - f0, seconds: (performance.now() - t) / 1000,
             tier: s.renderer.qualityTier,
             renderScale: s.renderer.renderScale }; })()`);
  if (outDir) writeFileSync(join(outDir, "moving.png"), await canvasPng());
  await tab.eval(`window.soar.camera.keys.delete("w"); true`);
  console.log(`in motion: the live loop submitted ${moving.frames} frames in ` +
              `${moving.seconds.toFixed(2)} s at ${moving.tier}, render scale ` +
              `${moving.renderScale} (the page's pace, not the GPU's)`);

  // witness's sample alone, at the window's size, fenced.
  const timing = await tab.eval(`(async () => {
    const s = window.soar;
    const r = s.renderer;
    const w = r.witness;
    const d = s.device;
    const U = await import("${server.base}/soar/uniforms.js");
    s._capturing = true;                       // the live loop stays off
    try {
      // The tier's grid of the depth toward the sun may still be filling, on
      // a busy card for longer than the flight so far: a draw timed then
      // shares the card with the fill, and its end unwrites the parameters.
      await w.gridReady;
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
      return { median: ms[ms.length >> 1], low: ms[0], high: ms[ms.length - 1],
               grid: w.tauDivisor };
    } finally {
      s._capturing = false;
      s._wake("witness_flight");
    }
  })()`);
  console.log(`witness's sample at ${W}x${H}, 1 ray a pixel, ${tier}'s settings, ` +
              `grid /${timing.grid}: ` +
              `median ${timing.median.toFixed(1)} ms (${timing.low.toFixed(1)}` +
              `-${timing.high.toFixed(1)} over ${SAMPLES})`);
  for (const line of said) console.log(`  ${line}`);
  await done(0);
} catch (err) {
  console.error(`witness_flight: ${err.message}`);
  for (const line of said) console.error(`  ${line}`);
  await done(err.code ?? 2);
}
