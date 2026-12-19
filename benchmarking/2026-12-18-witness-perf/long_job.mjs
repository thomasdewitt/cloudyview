// What a page is told when the driver ends a job that ran too long.
//
//   node benchmarking/2026-12-18-witness-perf/long_job.mjs [--cdp 9334] \
//       [--seconds 0.5,3] [--threads 1048576]
//
// A compute job of a chosen length is made in a bare page of the Chrome at
// --cdp (its card is the Chrome's): every thread runs a loop of whole-number
// arithmetic and writes its result. For each length asked for, the page
// notes everything WebGPU could tell it: the three error scopes around the
// submit, uncapturederror, device.lost, how and when onSubmittedWorkDone
// and a readback's mapAsync settle, and whether what was read back is what
// the loop gives (64 threads' results are worked out again on the CPU, and
// the zeros are counted: the buffer starts as zeros). Then a short job
// again, to see whether the device still works.
//
// Read beside it the kernel's log for the driver's reset
// (journalctl -k | grep "ring gfx").

import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const repo = join(here, "..", "..");
const { openTab, requireHardwareAdapter, serveTree } =
  await import(join(repo, "tools", "soar_cdp.mjs"));

const argv = process.argv.slice(2);
const option = (name, fallback) => {
  const i = argv.indexOf(name);
  return i < 0 ? fallback : argv[i + 1];
};
const cdpPort = option("--cdp", "9334");
const seconds = option("--seconds", "0.5,3").split(",").map(Number);
const threads = Number(option("--threads", String(1 << 20)));

const server = await serveTree(join(repo, "web"));
let tab = null;
try {
  tab = await openTab(cdpPort);
  await tab.goto(`${server.base}/`);
  console.log(`# adapter: ${await requireHardwareAdapter(tab)}`);
  const report = await tab.eval(`(async () => {
    const adapter = await navigator.gpu.requestAdapter();
    const device = await adapter.requestDevice();
    const said = { uncaptured: [], lost: null };
    device.addEventListener("uncapturederror",
                            (e) => said.uncaptured.push(String(e.error?.message)));
    device.lost.then((info) => { said.lost = { reason: info.reason, message: info.message }; });
    const N = ${threads};
    const module = device.createShaderModule({ code: \`
      @group(0) @binding(0) var<storage, read_write> out: array<u32>;
      @group(0) @binding(1) var<uniform> p: vec4<u32>;
      @compute @workgroup_size(64)
      fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
          if (gid.x >= p.y) { return; }
          var a = gid.x;
          for (var i = 0u; i < p.x; i = i + 1u) {
              a = a * 1664525u + 1013904223u;
          }
          out[gid.x] = a | 1u;
      }\` });
    const pipeline = device.createComputePipeline({
      layout: "auto", compute: { module, entryPoint: "main" } });
    const params = device.createBuffer({
      size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const expect = (x, iters) => {
      let a = x >>> 0;
      for (let i = 0; i < iters; i++) a = (Math.imul(a, 1664525) + 1013904223) >>> 0;
      return (a | 1) >>> 0;
    };
    const settle = (promise, limitMs) => {
      const t = performance.now();
      return Promise.race([
        promise.then(() => ({ how: "resolved", ms: performance.now() - t }),
                     (e) => ({ how: "rejected", ms: performance.now() - t,
                               error: String(e?.message ?? e) })),
        new Promise((ok) => setTimeout(
          () => ok({ how: "not settled", ms: limitMs }), limitMs))]);
    };
    const run = async (iters) => {
      const out = device.createBuffer({
        size: N * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
      const group = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: out } },
                  { binding: 1, resource: { buffer: params } }] });
      device.queue.writeBuffer(params, 0, new Uint32Array([iters, N, 0, 0]));
      for (const kind of ["validation", "out-of-memory", "internal"]) {
        device.pushErrorScope(kind);
      }
      const enc = device.createCommandEncoder();
      const cp = enc.beginComputePass();
      cp.setPipeline(pipeline);
      cp.setBindGroup(0, group);
      cp.dispatchWorkgroups(Math.ceil(N / 64));
      cp.end();
      const t0 = performance.now();
      device.queue.submit([enc.finish()]);
      const scopes = {};
      for (const kind of ["internal", "out-of-memory", "validation"]) {
        const e = await device.popErrorScope();
        scopes[kind] = e ? String(e.message) : null;
      }
      const done = await settle(device.queue.onSubmittedWorkDone(), 60000);
      const staging = device.createBuffer({
        size: N * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const enc2 = device.createCommandEncoder();
      enc2.copyBufferToBuffer(out, 0, staging, 0, N * 4);
      device.queue.submit([enc2.finish()]);
      const mapped = await settle(staging.mapAsync(GPUMapMode.READ), 60000);
      const r = { iters, submitToDoneMs: performance.now() - t0, scopes, done, mapped,
                  uncaptured: said.uncaptured.slice(), lost: said.lost };
      if (mapped.how === "resolved") {
        const got = new Uint32Array(staging.getMappedRange());
        let zeros = 0;
        for (let i = 0; i < N; i++) if (got[i] === 0) zeros++;
        let right = 0;
        const step = Math.floor(N / 64);
        for (let k = 0; k < 64; k++) {
          const x = k * step + (k % 7);
          if (got[x] === expect(x, iters)) right++;
        }
        r.zeros = zeros;
        r.rightOf64 = right;
        staging.unmap();
      }
      staging.destroy();
      out.destroy();
      return r;
    };
    // How long an iteration takes here: grow the loop until a job is a
    // fifth of a second, then scale.
    let iters = 256;
    let ms = 0;
    for (;;) {
      const r = await run(iters);
      ms = r.done.ms;
      if (ms > 200 || iters > (1 << 22)) break;
      iters *= 4;
    }
    const perIter = ms / iters;
    const rows = [{ what: "the measure", iters, ms }];
    for (const s of ${JSON.stringify(seconds)}) {
      const n = Math.min(Math.round(s * 1000 / perIter), 0xffffffff);
      rows.push({ what: s + " s asked", ...(await run(n)) });
      if (said.lost) break;
    }
    if (!said.lost) rows.push({ what: "a short job after", ...(await run(iters)) });
    return rows;
  })()`);
  for (const row of report) console.log(JSON.stringify(row));
} finally {
  await tab?.close();
  server.close();
}
