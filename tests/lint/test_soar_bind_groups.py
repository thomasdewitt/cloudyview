"""Every host must bind exactly what the shader (uniforms.wgsl) declares, and
no pipeline of the browser's may ask for more than WebGPU gives every device.

Group 0 is the scene: the uniform block, the field and what it stands on. Each
host has one layout of it and one bind group (soar/lightbake.py and
web/soar/lightbake.js, FieldOnDevice), which every march, bake and pass of the
night city takes. A binding the shader declares and a host omits is a
validation error at pipeline creation: loud in Python, where the suite compiles
the shader every run, and unseen in the browser until someone opens the app on
a machine with a graphics card. So the binding table is compared as text: the
numbers the shader declares, against the numbers each host lists. It knows
numbers, not what is plugged into them.

The limits are the other half. Here a device is asked for all its adapter has;
the browser's is asked for little more than the defaults (gpu.js), and a
stage that reads 17 textures compiles in every Python test and fails in the
browser. (The picture over the night city's clouds did, 2026-12-23.)

The second half skips without node; nothing here needs a GPU.
"""

import json
import re
import shutil
import subprocess
import textwrap

import pytest

from cloudyview.soar import shader

from tests.conftest import REPO

SOURCE = shader.assemble("citymarch")
HOSTS = {"lightbake.js": REPO / "web/soar/lightbake.js",
         "lightbake.py": REPO / "cloudyview/soar/lightbake.py"}


def _declared(group):
    """{binding: name} of the shader's declarations in `group`."""
    found = {int(n): name for n, name in re.findall(
        rf"@group\({group}\)\s*@binding\((\d+)\)\s*var(?:<[^>]*>)?\s*(\w+)\s*:",
        SOURCE)}
    assert found, "no bindings found: the regex has gone stale"
    return found


def _call(source, anchor):
    """The binding numbers in the brackets that open after `anchor`."""
    start = source.index(anchor)
    depth = 0
    for j in range(source.index("(", start), len(source)):
        depth += (source[j] in "([{") - (source[j] in ")]}")
        if depth == 0:
            return [int(n) for n in re.findall(r'"?binding"?:\s*(\d+)',
                                               source[start:j + 1])]
    raise AssertionError(f"unbalanced brackets after {anchor}")


@pytest.mark.parametrize("host,anchor", [
    ("lightbake.js", "const scene = device.createBindGroupLayout("),
    ("lightbake.js", 'return this.device.createBindGroup({\n      label: "witness-scene"'),
    ("lightbake.py", "self.scene_layout = d.create_bind_group_layout("),
    ("lightbake.py", "return self.device.create_bind_group(\n            layout=self.scene_layout"),
])
def test_every_host_binds_the_scene_the_shader_declares(host, anchor):
    assert _call(HOSTS[host].read_text(), anchor) == sorted(_declared(0))


# The defaults every WebGPU device has, of what a stage may be given.
_LIMITS = {"texture": 16, "sampler": 16, "storage": 8, "uniform": 12}

_JS = textwrap.dedent("""
    import { readFileSync } from "node:fs";
    import { programsOf } from "%s";
    globalThis.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
    globalThis.GPUBufferUsage = new Proxy({}, { get: () => 1 });
    globalThis.GPUTextureUsage = globalThis.GPUBufferUsage;
    const laid = [];
    const kindOf = (e) => (e.texture ? "texture" : e.sampler ? "sampler"
      : e.buffer ? (e.buffer.type ?? "uniform").replace("read-only-", "") : "other");
    const device = {
      createBindGroupLayout: (d) => d, createBindGroup: (d) => d,
      createPipelineLayout(d) {
        const counts = {};
        for (const e of d.bindGroupLayouts.flatMap((g) => g.entries)) {
          if (e.visibility & GPUShaderStage.FRAGMENT) {
            counts[kindOf(e)] = (counts[kindOf(e)] ?? 0) + 1;
          }
        }
        laid.push(counts);
        return d;
      },
    };
    const { city } = JSON.parse(readFileSync("%s", "utf8"));
    programsOf(device, { modules: {}, graph: city }).city;
    console.log(JSON.stringify(laid));
""")


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_the_browsers_layouts_keep_to_what_every_device_has():
    out = subprocess.run(
        ["node", "--input-type=module", "-e",
         _JS % ((REPO / "web/soar/renderer/programs.js").as_uri(),
                REPO / "web/soar/shader/manifest.json")],
        capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    laid = json.loads(out.stdout)
    # The lens's air's, the city's passes', and its clouds', picture's and steam's.
    assert len(laid) == len(shader.manifest()["city"]["passes"]) + 4
    for counts in laid:
        assert counts["texture"] >= 8       # the scene's own: the count counts
        for kind, n in counts.items():
            assert n <= _LIMITS[kind], (kind, n)
    # The clouds' pass, the fullest, has room for one texture more.
    assert max(counts["texture"] for counts in laid) < _LIMITS["texture"]


def test_the_city_reads_what_is_laid_out_for_it():
    """Group 1: what the city's passes read of each other is the manifest's,
    in both hosts; what is made of them is laid out by hand in each."""
    declared = _declared(1)
    js = (REPO / "web/soar/renderer/programs.js").read_text()
    py = (REPO / "cloudyview/soar/nightcity.py").read_text()
    by_hand = {}
    for name, line_js, line_py in (
            ("clouds", '"soar-under-clouds"', "self.march_reads = reads("),
            ("picture", '"soar-over-clouds"', "self.over_reads = reads(")):
        at = js.index(line_js)
        numbers = [int(n) for n in re.findall(
            r'texture\((\d+), ', js[at:js.index("});", at)])]
        assert numbers == [int(n) for n in re.findall(
            r"_(\d+)=", py[py.index(line_py):].split("\n")[0])], name
        by_hand[name] = numbers
    assert {declared[n] for n in by_hand["picture"]} == {
        "surface_buf", "veil_buf", "cloud_layer"}
    assert [declared[n] for n in by_hand["clouds"]] == ["surface_buf"]
