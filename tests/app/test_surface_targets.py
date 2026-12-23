"""The textures of a frame over the night city, made once a size and retired.

Both hosts hold, per render size, the targets shader/manifest.json lists for
the city's passes and the layer of clouds. What is pinned here, on a counting
stand-in for the GPU device (no GPU needed):

- A second ensure of the same size allocates nothing, in either host, and
  another stride makes the layer of clouds anew and nothing else (in the
  browser, where a flight at rest changes it).
- A set made and then not kept (two ensures of one size racing in the
  browser, each allocating: the later finds the other's set already there) is
  retired, and its textures are destroyed only after the queue reports the
  submitted work done, never while a frame in flight may still read them.

The node half skips without node.
"""

import json
import shutil
import subprocess
import textwrap

import pytest

from cloudyview.soar import shader
from cloudyview.soar.nightcity import NightCity
from cloudyview.soar.passgraph import PassGraph

from tests.conftest import REPO

TARGETS = shader.manifest()["city"]["targets"]


class _Tex:
    def create_view(self):
        return self


class _Device:
    def __init__(self):
        self.made = 0

    def create_texture(self, **_):
        self.made += 1
        return _Tex()

    def create_bind_group(self, **_):
        return "group"

    create_bind_group_layout = create_pipeline_layout = create_bind_group


def test_python_host_allocates_a_size_once():
    import wgpu
    r = object.__new__(NightCity)
    r.wgpu, r.device = wgpu, _Device()
    r.targets = r.march_reads = r.over_reads = None
    r.graph = PassGraph(r.device, wgpu, None, None)
    first = r._targets((8, 8), 1)
    # The passes', the layer of clouds, a sample and the two means.
    assert r.device.made == len(TARGETS) + 4
    assert r._targets((8, 8), 1) is first
    assert r.device.made == len(TARGETS) + 4


_JS = textwrap.dedent("""
    import { readFileSync } from "node:fs";
    import { nightcity } from "%s";
    import { PassGraph } from "%s";

    globalThis.GPUTextureUsage = { RENDER_ATTACHMENT: 16, TEXTURE_BINDING: 4 };
    globalThis.GPUShaderStage = { FRAGMENT: 2 };
    const made = [];
    let destroyed = 0;
    let pendingDone = [];
    const device = {
      pushErrorScope() {}, async popErrorScope() { return null; },
      createTexture(d) {
        const t = { label: d.label, createView: () => ({}),
                    destroy: () => { destroyed++; } };
        made.push(d.label);
        return t;
      },
      createBindGroup() { return {}; },
      createBindGroupLayout() { return {}; },
      createPipelineLayout() { return {}; },
      queue: { onSubmittedWorkDone: () => new Promise((res) => {
        pendingDone.push(res); }) },
    };
    const { city } = JSON.parse(readFileSync("%s", "utf8"));
    const r = { ...nightcity, device,
                surfaceGraph: new PassGraph(device, "city", city, {}, {}),
                _programs: { city: { underCloudsLayout: {}, overCloudsLayout: {} } } };
    const out = {};
    const targets = { w: 8, h: 8 };
    await r._ensureCityTargets(targets, 1);
    out.first = made.length;
    await r._ensureCityTargets(targets, 1);
    out.again = made.length - out.first;
    await r._ensureCityTargets(targets, 2);
    out.stride = made.slice(out.first);
    const layers = pendingDone.length;
    // Two ensures of one fresh size, racing: both allocate; the later keeps
    // the earlier's set and retires its own.
    const raced = { w: 16, h: 16 };
    const before = made.length;
    await Promise.all([r._ensureCityTargets(raced, 1),
                       r._ensureCityTargets(raced, 1)]);
    out.raced = { made: made.length - before, destroyedNow: destroyed,
                  retirePending: pendingDone.length - layers };
    // The GPU reports the submitted work done: only now are the retired
    // textures destroyed.
    for (const res of pendingDone) res();
    await new Promise((res) => setTimeout(res, 0));
    out.destroyedAfterDone = destroyed;
    console.log(JSON.stringify(out));
""") % ((REPO / "web" / "soar" / "renderer" / "nightcity.js").as_uri(),
       (REPO / "web" / "soar" / "passgraph.js").as_uri(),
       REPO / "web" / "soar" / "shader" / "manifest.json")


@pytest.fixture(scope="module")
def js():
    if shutil.which("node") is None:
        pytest.skip("needs node")
    out = subprocess.run(["node", "--input-type=module", "-e", _JS],
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


PASSES_TEXTURES = sum("over" not in t for t in TARGETS.values())


def test_browser_host_makes_a_size_once(js):
    assert js["first"] == PASSES_TEXTURES + 1       # and the layer of clouds
    assert js["again"] == 0
    assert js["stride"] == ["soar-clouds-4x4"]


def test_retired_textures_wait_for_the_gpu(js):
    # Both racers allocated a whole set, and one of them the layer of clouds;
    # the set not kept is retired but destroyed nothing while the queue had not
    # reported its work done ...
    assert js["raced"]["made"] == 2 * PASSES_TEXTURES + 1, js["raced"]
    assert js["raced"]["destroyedNow"] == 0, js["raced"]
    assert js["raced"]["retirePending"] >= 1, js["raced"]
    # ... and destroyed that set's textures once it had, and the layer of
    # clouds the change of stride left.
    assert js["destroyedAfterDone"] == PASSES_TEXTURES + 1
