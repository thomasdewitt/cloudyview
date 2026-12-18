// The CPU functions after a lighting's walk (cellFlux, gridFlux, profileOf,
// airScattered, marchLightOf) on seeded inputs: digests of their bytes,
// saved (save DIR) or compared with a saved set (against DIR), and their
// times. Run `save` before a change meant not to move a bit, `against`
// after. No GPU.
//
//   node benchmarking/2026-12-17-browser-lighting/fixed_ab.mjs save|against DIR
import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const SOAR = fileURLToPath(new URL("../../web/soar", import.meta.url));
const LB = await import(`${SOAR}/lightbake.js`);
const LM = await import(`${SOAR}/lightmarch.js`);
const [mode, dir] = process.argv.slice(2);

function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const fill = (arr, r, lo, hi) => { for (let i = 0; i < arr.length; i++) arr[i] = lo + (hi - lo) * r(); return arr; };

const out = {};
const times = {};
const timed = (name, f) => {
  const t = performance.now();
  const v = f();
  times[name] = performance.now() - t;
  return v;
};
const bytesOf = (a) => Buffer.from(a.buffer, a.byteOffset, a.byteLength);

// cellFlux: 2 M cells (congestus has about 25 M).
{
  const r = rng(1), n = 2_000_000;
  const sums = [0, 1, 2, 3].map(() => fill(new Float32Array(n), r, 0, 50));
  const volumes = fill(new Float64Array(n), r, 1e6, 3e6);
  const { flux, se } = timed("cellFlux 2M", () => LB.cellFlux(sums,
    { rounds: 8, eRef: 1.37, area: 2.4e9, perRound: 8388608, volumes }));
  out.cellFlux = [flux, se];
}
// gridFlux: 600 k cells.
{
  const r = rng(2), gridDims = [100, 100, 60], cells = 600000;
  const gridSum = fill(new Float64Array(cells * 3), r, 0, 1e3);
  const gridSq = fill(new Float64Array(cells), r, 0, 1e5);
  const clear = fill(new Float64Array(cells), r, 0, 1.6e9);
  const profile = fill(new Float32Array(60 * 3), r, 0, 2);
  const { grid, gridSe } = timed("gridFlux 600k", () => LB.gridFlux(gridSum, gridSq,
    { rounds: 8, clear, gridCell: [6000, 6000, 250], levelDz: 250, perWeight: 0.31,
      profile, gridDims }));
  out.gridFlux = [grid, gridSe];
}
// profileOf: 160 levels, 8 rounds.
{
  const r = rng(3), levels = 160, rounds = 8;
  const words = 3 * levels * LB.MU_BINS * LB.PHI_BINS + LB.LEVEL_TAIL;
  const rows = Array.from({ length: rounds }, () => fill(new Float64Array(words), r, 0, 1e4));
  const p = timed("profileOf 160x8", () => LB.profileOf(rows,
    { levels, levelDz: 250, perWeight: 0.31, period: [9000, 7000] }));
  out.profileOf = [p.profile, p.profileSe, p.profileRadiance,
                   new Float64Array(Object.values(p.leaving).flat())];
}
// airScattered, two hazes, twice each (the second is what a next sun pays).
{
  const r = rng(4), levels = 160;
  const radiance = fill(new Float64Array(levels * LB.MU_BINS * LB.PHI_BINS * 3), r, 0, 3);
  for (const g of [0.7, 0.55]) {
    for (const k of [1, 2]) {
      const [m, h] = timed(`airScattered g ${g} #${k}`, () => LM.airScattered(radiance, levels, g));
      out[`airScattered ${g} ${k}`] = [m, h];
    }
  }
}
// marchLightOf of a stand-in light: 2 M cells of flux, a 100 x 100 x 60 grid.
{
  const r = rng(5), levels = 160, cells = 2_000_000, gridDims = [100, 100, 60];
  const sun = fill(new Float32Array(cells * 3), r, 0, 4);
  const light = {
    air: { haze_g: 0.7 }, profile: fill(new Float32Array(levels * 3), r, 0, 2),
    sunIrradiance: [1.9, 1.85, 1.6], total: () => sun,
    profileRadiance: fill(new Float32Array(levels * LB.MU_BINS * LB.PHI_BINS * 3), r, 0, 3),
    airGridDims: gridDims, airGrid: fill(new Float32Array(600000 * 3), r, 0, 2),
    airGridCell: [6000, 6000, 250], airGridLo: [0, 0],
    field: { zLevels: null }, shape: [1, 1, 1], bmin: [0, 0, 0], bmax: [1, 1, 1],
    periodic: true, windSpeed: 5, ice: null, sunAzimuth: 100, sunElevation: 51.5,
    sunHalfAngleDeg: 0.27, cellVoxels: 4, cellDims: [1, 1, 1], phase: "x",
    margin: 0, levelDz: 250, photons: { sun: 1 }, stats: { rounds: 8, seed: 0 },
  };
  timed("marchLightOf warm-up", () => LM.marchLightOf(light));
  const m = timed("marchLightOf 2M", () => LM.marchLightOf(light));
  out.marchLightOf = [m.flux, m.j, m.grid, m.profile];
}

const digests = {};
for (const [name, arrays] of Object.entries(out)) {
  digests[name] = arrays.map((a) => createHash("sha256").update(bytesOf(a)).digest("hex").slice(0, 16));
}
for (const [name, ms] of Object.entries(times)) console.log(`${name.padEnd(26)} ${ms.toFixed(0).padStart(6)} ms`);
if (mode === "save") {
  mkdirSync(dir, { recursive: true });
  writeFileSync(join(dir, "digests.json"), JSON.stringify(digests, null, 1));
  console.log(`saved ${Object.keys(digests).length} outputs' digests`);
} else {
  const want = JSON.parse(readFileSync(join(dir, "digests.json"), "utf8"));
  let bad = 0;
  for (const name of Object.keys(want)) {
    const same = JSON.stringify(want[name]) === JSON.stringify(digests[name]);
    if (!same) bad++;
    console.log(`${same ? "same" : "DIFFERENT"}  ${name}`);
  }
  console.log(bad ? `${bad} differ` : "every output the same to the bit");
  process.exitCode = bad ? 1 : 0;
}
