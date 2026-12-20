// The app's own governor (web/soar/viewer/autotier.js) over witness's frames
// along a flight, as governor_replay.py does with a copy of it: the moves,
// the time at each tier, and how many frames a second were flown.
//
//   node governor_flights.mjs FRAMES.json [--from TIER] [--present-ms 3]
//        [--sequence water:20,opening:20] [--soar DIR] [--seconds 30]
//
// FRAMES.json is flight_frames.mjs's: { speed, spacing_m, flights: { name:
// { tiers: { tier: [ms, …] } } } }, a frame every spacing_m along the line. A
// tier it has no frames of is flown as the next one up that has. --soar is
// another checkout's web/soar, to replay an older governor.
//
// The clock goes frame by frame: a frame's rAF delta is its time plus
// present-ms, and at least one vsync at 60 Hz; the camera goes on by speed
// times the delta, at most 0.1 s of it. Nothing is drawn.
import { readFileSync } from "node:fs";
import { fileURLToPath, pathToFileURL } from "node:url";
import { parseArgs } from "node:util";

const { values, positionals } = parseArgs({ allowPositionals: true, options: {
  from: { type: "string", default: "high" }, "present-ms": { type: "string", default: "3" },
  sequence: { type: "string" }, seconds: { type: "string", default: "30" },
  soar: { type: "string", default: fileURLToPath(new URL("../../web/soar", import.meta.url)) } } });
globalThis.location = { search: "" };
const soar = pathToFileURL(values.soar).href;
const K = await import(`${soar}/constants.js`);
const { autotier } = await import(`${soar}/viewer/autotier.js`);
const { witnessing } = await import(`${soar}/viewer/witnessing.js`);
console.info = () => {};
const ORDER = K.QUALITY_TIERS_CHEAPEST_FIRST;
const data = JSON.parse(readFileSync(positionals[0]));
const present = Number(values["present-ms"]);

const seriesOf = (flight, tier) => {
  const { tiers } = data.flights[flight];
  return tiers[ORDER.slice(ORDER.indexOf(tier)).find((t) => tiers[t])];
};

function fly(sequence) {
  let now = 0;
  performance.now = () => now;
  const moves = [], at = {}, slow = { ms: 0 };
  const move = (what) => moves.push(`${(now / 1000).toFixed(1)} s ${what}`);
  const v = {
    ...autotier, _autoTier: true, qualityTier: values.from, tierMeasured: {},
    ui: { notice() {}, allows: () => true }, _applyTierDefaults() {}, flyRendererPicked() {},
    refuseWitness(why) { move("witness refused"); return witnessing.refuseWitness?.call(this, why); },
    renderer: { witnessActive: true, rendererKind: "witness", qualityTier: values.from,
                setQualityTier(t) { move(`${this.qualityTier} -> ${t}`); this.qualityTier = t; } } };
  v._armGovernor();
  let frames = 0, end = 0;
  for (const [flight, seconds] of sequence) {
    end += seconds * 1000;
    let s = 0;
    while (now < end) {
      const tier = v.qualityTier;
      const series = seriesOf(flight, tier);
      const ms = Math.max(1000 / 60,
        series[Math.round(s / data.spacing_m) % series.length] + present);
      now += ms;
      s += data.speed * Math.min(ms / 1000, 0.1);
      at[tier] = (at[tier] ?? 0) + ms;
      if (ms > 1000 / 24) slow.ms += ms;
      frames += 1;
      v._governorFrame(ms);
    }
  }
  return { moves, at, slow: slow.ms / now, fps: frames / (now / 1000), seconds: now / 1000 };
}

const runs = values.sequence
  ? { [values.sequence]: values.sequence.split(",").map((part) => part.split(":")).map(([n, x]) => [n, Number(x)]) }
  : Object.fromEntries(Object.keys(data.flights).map((n) => [n, [[n, Number(values.seconds)]]]));
for (const [label, sequence] of Object.entries(runs)) {
  const got = fly(sequence);
  const total = Object.values(got.at).reduce((a, b) => a + b, 0);
  console.log(`${label}: ${got.moves.length} moves; ` +
    Object.entries(got.at).map(([t, ms]) => `${t} ${(100 * ms / total).toFixed(0)} %`).join(", ") +
    `; under 24 fps ${(100 * got.slow).toFixed(0)} % of the time; ${got.fps.toFixed(0)} fps mean`);
  if (got.moves.length) console.log(`    ${got.moves.join("; ")}`);
}
