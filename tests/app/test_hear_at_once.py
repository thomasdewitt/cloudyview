"""web/soar/gpu.js acquireDevice: where the browser asks the card what is done
only every 100 ms, as Firefox does, a wait still ends when the work does."""

import json
import shutil
import subprocess

import pytest

from tests.conftest import REPO

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs node")

# A card whose work takes WORK_MS, in a browser that asks it every LOOK_MS and
# at every submit. Work is a submit that is not empty.
_JS = """
const LOOK_MS = %d, WORK_MS = 10;
globalThis.GPUBufferUsage = { MAP_READ: 1, COPY_DST: 8 };
let doneAt = 0, empty = 0, waits = [];
const look = () => {
  if (performance.now() < doneAt) return;
  for (const end of waits.splice(0)) end();
};
const looking = setInterval(look, LOOK_MS);
const wait = () => new Promise((end) => waits.push(end));
const queue = {
  onSubmittedWorkDone: wait,
  submit(jobs) {
    if (jobs.length) doneAt = performance.now() + WORK_MS;
    else empty += 1;
    look();
  },
};
const { acquireDevice } = await import("%s");
const device = await acquireDevice({
  limits: {}, features: new Set(),
  requestDevice: async () => ({ queue, createBuffer: (d) => ({ usage: d.usage, mapAsync: wait }) }),
});
const time = async (end) => {
  const t0 = performance.now();
  device.queue.submit([1]);
  await end();
  return performance.now() - t0;
};
const buffer = device.createBuffer({ usage: GPUBufferUsage.MAP_READ });
const out = { done: await time(() => device.queue.onSubmittedWorkDone()),
              mapped: await time(() => buffer.mapAsync(1)),
              both: await time(() => Promise.all([buffer.mapAsync(1),
                                                  device.queue.onSubmittedWorkDone()])),
              plain: device.createBuffer({ usage: 8 }).mapAsync === wait };
out.empty = empty;
await new Promise((r) => setTimeout(r, 40));
out.after = empty;            // nothing waits, nothing is asked
clearInterval(looking);
console.log(JSON.stringify(out));
"""


def _run(look_ms):
    js = _JS % (look_ms, (REPO / "web/soar/gpu.js").as_uri())
    done = subprocess.run(["node", "--input-type=module", "-e", js],
                          capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_a_late_browser_is_made_to_look():
    out = _run(100)
    for name in ("done", "mapped", "both"):
        assert 9 <= out[name] < 60, out
    assert out["empty"] > 0 and out["after"] == out["empty"]
    assert out["plain"], "a buffer nobody maps is left alone"


def test_a_prompt_browser_is_left_alone():
    out = _run(1)
    assert out["empty"] == 0, out
