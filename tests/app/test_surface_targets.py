"""The textures a traced surface's passes need, made once a size and retired.

Both hosts hold, per render size, the targets shader/manifest.json lists for
the surface. What is pinned here, on a counting stand-in for the GPU device
(no GPU needed):

- A second ensure of the same size allocates nothing, in either host.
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

from cloudyview.soar.passgraph import PassGraph, surface_targets
from cloudyview.soar.renderer import SoarRenderer

from tests.conftest import REPO

RENDERER_JS = REPO / "web" / "soar" / "renderer.js"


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
    r = object.__new__(SoarRenderer)
    r.wgpu, r.device = wgpu, _Device()
    r._targets = None
    r._surface_dummy, r._veil_dummy = _Tex(), _Tex()
    r._surface_layout = None
    r._graph = PassGraph(r.device, wgpu, "city", None, None)
    r._ensure_targets((8, 8))
    first = r.device.made
    assert first >= len(surface_targets("city"))
    r._ensure_targets((8, 8))
    assert r.device.made == first


_JS = textwrap.dedent("""
    import { readFileSync } from "node:fs";
    import { Renderer } from "%s";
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
    const r = Object.create(Renderer.prototype);
    r.device = device;
    const { surfaces } = JSON.parse(readFileSync("%s", "utf8"));
    r.surfaceGraph = new PassGraph(device, "city", surfaces.city, {}, {});
    r._surfaceDummy = { createView: () => ({}) };
    r.surfaceLayout = {};
    const out = {};
    const targets = { w: 8, h: 8 };
    await r._ensureSurfaceTarget(targets);
    out.first = made.length;
    await r._ensureSurfaceTarget(targets);
    out.again = made.length - out.first;
    // Two ensures of one fresh size, racing: both allocate; the later keeps
    // the earlier's set and retires its own.
    const raced = { w: 16, h: 16 };
    const before = made.length;
    await Promise.all([r._ensureSurfaceTarget(raced),
                       r._ensureSurfaceTarget(raced)]);
    out.raced = { made: made.length - before, destroyedNow: destroyed,
                  retirePending: pendingDone.length };
    // The GPU reports the submitted work done: only now are the retired
    // textures destroyed.
    for (const res of pendingDone) res();
    await new Promise((res) => setTimeout(res, 0));
    out.destroyedAfterDone = destroyed;
    console.log(JSON.stringify(out));
""") % (RENDERER_JS.as_uri(),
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


def test_browser_host_makes_a_size_once(js):
    assert js["first"] == sum("over" not in t
                              for t in surface_targets("city").values())
    assert js["again"] == 0


def test_retired_textures_wait_for_the_gpu(js):
    per_set = js["first"]
    # Both racers allocated a whole set; the one not kept is retired but
    # destroyed nothing while the queue had not reported its work done ...
    assert js["raced"]["made"] == 2 * per_set, js["raced"]
    assert js["raced"]["destroyedNow"] == 0, js["raced"]
    assert js["raced"]["retirePending"] >= 1, js["raced"]
    # ... and destroyed that set's textures once it had.
    assert js["destroyedAfterDone"] == per_set
