// Where the app's own choice of tier settles, on a card whose frames cost.mjs
// has timed: the app's probe and governor (web/soar/viewer/autotier.js) over
// those times, first at load over the opening view, then flown from view to
// view and back.
//
//   node benchmarking/2026-12-21-overnight/settle.mjs [FILE.jsonl] \
//        [--window 1920x1080] [--seconds 40] [--present-ms 3]
//
// FILE holds cost.mjs's rows for the four tiers as they ship, of any number of
// cards and fields (tier_times.jsonl, beside this, if none is named). Times go by the window's pixels over the measured one's. Each is
// flown twice: with the queue for a clock, where the renderer knows what a
// frame costs the card, and on the screen's beat alone, as in Firefox. A
// frame's rAF delta is its time plus present-ms, at least one vsync at 60 Hz.
// Nothing is drawn.
import { readFileSync } from "node:fs";
import { parseArgs } from "node:util";

const { values, positionals } = parseArgs({ allowPositionals: true, options: {
  window: { type: "string", default: "1920x1080" }, seconds: { type: "string", default: "40" },
  "present-ms": { type: "string", default: "3" } } });
globalThis.location = { search: "" };
const K = await import("../../web/soar/constants.js");
const { autotier } = await import("../../web/soar/viewer/autotier.js");
console.info = () => {};
const pixels = (w) => w[0] * w[1];
const window = values.window.split("x").map(Number);

function settle(ms, clock) {
  const views = Object.keys(ms);
  let now = 0, view = views[0];
  performance.now = () => now;
  const moves = [], at = {};
  let slow = 0, refused = null;
  const cost = () => ms[view][v.renderer.qualityTier];
  const v = {
    ...autotier, _autoTier: true, qualityTier: "minimal", tierMeasured: {}, canvas: {},
    _confirmed: true, _disposed: false, scene: {}, _probeClockVerdict: { clock, overheadMs: 0 },
    ui: { notice() {}, allows: () => true }, _applyTierDefaults() {}, flyRendererPicked() {},
    _wake() {}, refuseWitness(why) { refused ??= `${(now / 1000).toFixed(0)} s`; },
    renderer: { witnessActive: true, rendererKind: "witness", qualityTier: "minimal",
                witnessFrameMs: () => cost(),
                setQualityTier(t) {
                  if (t !== this.qualityTier) moves.push(`${(now / 1000).toFixed(0)} s ${t} (${view})`);
                  this.qualityTier = t; } } };
  const delta = () => Math.max(1000 / 60, cost() + Number(values["present-ms"]));
  v._beginAutoTier();
  if (v._probe) v._probe.clock = clock;
  for (let i = 0; i < 200 && v._probe; i++) {
    now += delta();
    v._probeFrame(clock === "queue" ? cost() : delta());
    if (v._probe && v._probe.clock === null) v._probe.clock = clock;
  }
  const loaded = v.renderer.qualityTier;
  moves.length = 0;
  now = 0;
  v._armGovernor();
  let end = 0;
  for (view of [...views, views[0]]) {
    end += Number(values.seconds) * 1000;
    while (now < end) {
      const dt = delta();
      now += dt;
      at[v.renderer.qualityTier] = (at[v.renderer.qualityTier] ?? 0) + dt;
      if (dt > 1000 / 24) slow += dt;
      v._governorFrame(dt);
    }
  }
  const share = Object.entries(at).map(([t, x]) => `${t} ${(100 * x / now).toFixed(0)} %`).join(", ");
  return `${clock.padEnd(7)} at load ${loaded}; in flight ${share}; under 24 fps ` +
    `${(100 * slow / now).toFixed(0)} %${refused ? `; witness refused at ${refused}` : ""}` +
    (moves.length ? `\n          ${moves.join(", ")}` : "");
}

const file = positionals[0] ?? new URL("tier_times.jsonl", import.meta.url);
const byRun = Object.groupBy(readFileSync(file, "utf8").trim().split("\n").map((l) => JSON.parse(l)),
                             (r) => `${r.adapter}|${r.demo}`);
for (const rows of Object.values(byRun)) {
  const ms = {};
  for (const r of rows) (ms[r.view] ??= {})[r.tier] = r.ms * pixels(window) / pixels(r.window);
  console.log(`${rows[0].demo} on ${rows[0].adapter}, ${values.window}: ` +
    Object.entries(ms).map(([w, t]) => `${w} ${K.QUALITY_TIERS_CHEAPEST_FIRST.map((x) => t[x]?.toFixed(1)).join("/")}`).join(", "));
  for (const clock of ["queue", "cadence"]) console.log(`  ${settle(ms, clock)}`);
}
