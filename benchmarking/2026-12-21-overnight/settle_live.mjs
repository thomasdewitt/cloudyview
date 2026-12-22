// The app choosing its own tier under witness, live: a page with no tier asked
// for, W held for a while and then let go, the tier and the held view's rung
// read twice a second.
//
//   node benchmarking/2026-12-21-overnight/settle_live.mjs --cdp 9343 --demo dycoms \
//        [--size 1920x1080] [--fly 25] [--rest 15] [--web web]
//
// Headless Chrome does not hold the loop back to the card's pace, so this
// says something only where the card keeps up with the page.
import { openTab, requireHardwareAdapter, serveTree } from "../../tools/soar_cdp.mjs";

const argv = process.argv.slice(2);
const option = (name, fallback) => {
  const i = argv.indexOf(name);
  return i < 0 ? fallback : argv[i + 1];
};
const demo = option("--demo", "dycoms");
const [W, H] = option("--size", "1920x1080").split("x").map(Number);
const fly = Number(option("--fly", "25")), rest = Number(option("--rest", "15"));
const server = await serveTree(option("--web", "web"));
let tab = null;
const done = async (code) => { await tab?.close(); server.close(); process.exit(code); };
try {
  tab = await openTab(option("--cdp", "9343"));
  await tab.send("Emulation.setDeviceMetricsOverride",
                 { width: W, height: H, deviceScaleFactor: 1, mobile: false });
  await tab.goto(`${server.base}/`);
  const adapter = await requireHardwareAdapter(tab);
  await tab.goto(`${server.base}/soar/`);
  await tab.eval(`localStorage.clear();
    localStorage.setItem("soar.mode", "research");
    localStorage.setItem("soar.tutorialDone", "1");
    localStorage.setItem("soar.tutorialResearchDone", "1"); true`);
  await tab.goto(`${server.base}/soar/?demo=${demo}&renderer=witness`);
  await tab.waitFor(`(() => { const L = document.getElementById("loading");
    if (L.classList.contains("failed") && !L.hidden) throw new Error(L.innerText);
    return window.soar?.scene && L.hidden && window.soar.renderer.witnessActive
      && !window.soar._probe; })()`, 600000);
  const seen = await tab.eval(`(async () => {
    const s = window.soar, R = s.renderer;
    if (s.ui.isOpen) s.resume({ capture: false });
    const seen = [], t0 = performance.now();
    const note = (what) => seen.push({ t: (performance.now() - t0) / 1000, what,
      tier: R.qualityTier, kind: R.rendererKind, scale: R.renderScale, rung: R.holdRung,
      rungs: R.holdRungCount, capped: R.holdCapped, sea: R.witness?.settings?.sea,
      lod: R.witness?.settings?.lodDegrees, accum: R.accumCount, ms: R.witnessFrameMs(),
      verdict: s._probeClockVerdict?.clock });
    const watch = async (what, seconds) => {
      const end = performance.now() + 1000 * seconds;
      while (performance.now() < end) { note(what); await new Promise((ok) => setTimeout(ok, 500)); }
    };
    note("loaded");
    s.camera.keys.add("w"); s._wake("settle_live");
    await watch("flying", ${fly});
    s.camera.keys.delete("w");
    await watch("let go", ${rest});
    return seen; })()`, 600000);
  console.log(`# ${demo} on ${adapter}, ${W}x${H}; the probe's clock: ${seen[0].verdict}`);
  let last = "";
  for (const { t, what, tier, kind, scale, rung, rungs, capped, sea, lod, accum, ms } of seen) {
    const line = `${what}: ${kind} ${tier}, scale ${scale}, rung ${rung} of ${rungs - 1}` +
      `${capped ? " (capped)" : ""}, sea ${sea}, step no shorter than ${lod} degrees`;
    if (line !== last) console.log(`${t.toFixed(1).padStart(5)} s  ${line}; ${ms?.toFixed(1)} ms, ${accum} averaged`);
    last = line;
  }
  console.log(`  end  ${seen.at(-1).accum} averaged`);
  await done(0);
} catch (err) {
  console.error(`settle_live: ${err.stack}`);
  await done(err.code ?? 2);
}
