// How long the app takes to compute a Witness lighting on the Mac:
//   node benchmarking/2026-12-23-mac/bake.mjs --cdp PORT --demo dycoms [--photons 1000000]
import { openTab, requireHardwareAdapter, serveTree } from "../../tools/soar_cdp.mjs";
const argv = process.argv.slice(2);
const option = (n, f) => { const i = argv.indexOf(n); return i < 0 ? f : argv[i + 1]; };
const demo = option("--demo", "dycoms"), photons = Number(option("--photons", "1000000"));
const server = await serveTree("web");
let tab = null, code = 0;
try {
  tab = await openTab(option("--cdp", "9376"));
  await tab.goto(`${server.base}/`);
  const adapter = await requireHardwareAdapter(tab);
  await tab.eval(`localStorage.setItem("soar.mode", "research"); localStorage.setItem("soar.tutorialDone", "1");
    localStorage.setItem("soar.tutorialResearchDone", "1"); true`);
  await tab.goto(`${server.base}/soar/?demo=${demo}&renderer=glimpse&tier=minimal`);
  await tab.waitFor(`(() => { const L = document.getElementById("loading");
    if (L.classList.contains("failed") && !L.hidden) throw new Error(L.innerText);
    return window.soar?.scene && L.hidden && window.soar.frameIndex > 0; })()`, 120000);
  const got = await tab.eval(`(async () => { const s = window.soar;
    s.openSunScreen(); s.setLightingPhotons(${photons});
    const t = performance.now(); await s.computeSunLighting();
    return { seconds: (performance.now() - t) / 1000, kind: s.renderer.rendererKind }; })()`, 170000);
  console.log(`# ${demo} on ${adapter}: a lighting of ${photons / 1e6} M photons in ${got.seconds.toFixed(1)} s; now drawn with ${got.kind}`);
} catch (err) { console.error(`bake: ${err.stack}`); code = 2; } finally { await tab?.close(); server.close(); }
process.exit(code);
