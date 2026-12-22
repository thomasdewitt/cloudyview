"""The passes a traced surface is drawn in are one list, run by both hosts.

shader/manifest.json lists the city's targets and passes; soar/passgraph.py
and web/soar/passgraph.js build and encode them. What would go wrong silently
is pinned here:

- the list holds together: every draw is a fragment entry with an output for
  each target its pass writes, no pass reads what it writes or what nothing
  has written yet, and a texture shared by two targets is done with as the
  one before the other takes it;
- every class of hit the shader sorts into is shaded, once;
- both hosts make the same pipelines and passes of the list, but for the
  textures the browser shares (this host draws in bands, and does not).

The node half skips without node.
"""

import json
import re
import shutil
import subprocess
import textwrap

import pytest

from cloudyview.soar import shader
from cloudyview.soar.passgraph import (PassGraph, surface_passes,
                                       surface_targets)

from tests.conftest import REPO

SOURCE = shader.assemble("city")
PASSES = surface_passes("city")
TARGETS = surface_targets("city")
# What the march composites (passes.wgsl, group 1's first bindings).
PICTURE = ("surface", "veil")


def _entries():
    """{fragment entry: (how many colours it returns, whether a depth)}."""
    structs = {m.group(1): m.group(2) for m in re.finditer(
        r"^struct (\w+) \{(.*?)^\}", SOURCE, re.S | re.M)}
    out = {}
    for m in re.finditer(r"@fragment\s+fn\s+(\w+)\s*\([^{]*?\)\s*->\s*"
                         r"([^{]+)\{", SOURCE):
        returned = structs.get(m.group(2).strip(), m.group(2))
        out[m.group(1)] = (len(re.findall(r"@location", returned)),
                           "@builtin(frag_depth)" in returned)
    return out


def test_every_draw_writes_what_its_pass_does():
    entries = _entries()
    for p in PASSES:
        for d in p["draws"]:
            colours, depth = entries[d["entry"]]
            assert colours == len(p["writes"]), (p["name"], d["entry"])
            # A class draw is tested against the depth it finds; any other
            # draw of a pass with a depth writes its own.
            assert depth == ("depth" in p and "class" not in d), d["entry"]


def test_every_pass_reads_what_is_there():
    """By texture, as the browser shares them: at every pass, each target it
    reads (or is drawn by the classes of) holds what its own pass wrote."""
    holds = {}
    texture = {t: spec.get("over", t) for t, spec in TARGETS.items()}
    for p in PASSES:
        by_class = any("class" in d for d in p["draws"])
        reads = list(p["reads"].values()) + ([p["depth"]] if by_class else [])
        for t in reads:
            assert holds.get(texture[t]) == t, (p["name"], t, holds)
        writes = list(p["writes"])
        if "depth" in p and not by_class:
            writes.append(p["depth"])
        assert not ({texture[t] for t in writes}
                    & {texture[t] for t in reads}), p["name"]
        holds.update({texture[t]: t for t in writes})
    for t in PICTURE:
        assert holds[texture[t]] == t


def test_a_shared_texture_has_one_format():
    for t, spec in TARGETS.items():
        if "over" in spec:
            assert spec["format"] == TARGETS[spec["over"]]["format"], t


def test_every_class_is_shaded_once():
    classes = {m.group(1): int(m.group(2)) for m in re.finditer(
        r"^const CITY_CLASS_(\w+): u32 = (\d+)u;", SOURCE, re.M)}
    assert max(classes.values()) < 16   # city_class_depth's sixteenths
    drawn = {p["name"]: sorted(d["class"] for d in p["draws"]
                               if "class" in d) for p in PASSES}
    assert drawn["shade"] == sorted(
        v for k, v in classes.items() if k not in ("NONE", "MIRROR_ADDS"))
    assert drawn["mirror"] == [classes["GROUND"]]
    # A reflected ray meets the walls, the ground and the roofs alone.
    assert drawn["reflected"] == sorted(classes[k] for k in (
        "GROUND", "FACADE", "ROOF", "MIRROR_ADDS"))


# The JS graph on a stand-in device: what it asked of it.
_JS = textwrap.dedent("""
    import { readFileSync } from "node:fs";
    import { PassGraph } from "%s";
    globalThis.GPUShaderStage = { FRAGMENT: 2 };
    globalThis.GPUTextureUsage = { RENDER_ATTACHMENT: 16, TEXTURE_BINDING: 4 };
    const city = JSON.parse(readFileSync("%s", "utf8")).surfaces.city;
    const device = {
      createBindGroupLayout: (d) => d, createPipelineLayout: (d) => d,
      createBindGroup: (d) => d,
      createTexture: (d) => ({ createView: () => d }),
    };
    const graph = new PassGraph(device, "city", city, "scene", "table");
    const set = graph.makeTargets(8, 4);
    const passes = [];
    const encoder = { beginRenderPass(d) {
      const p = { reads: [], draws: [], writes: d.colorAttachments.map(
        (a) => [a.view.format, Object.values(a.clearValue)]) };
      passes.push(p);
      return {
        setBindGroup(i, g) { if (i === 1) p.reads = g.entries.map(
          (e) => [e.binding, e.resource.format]); else p[`group${i}`] = g; },
        setPipeline(k) { p.draws.push([k]); },
        setViewport(x, y, w, h, z0, z1) { p.draws.at(-1).push(z0, z1); },
        draw() {}, end() {},
      };
    } };
    graph.encode(encoder, "scene", "table", graph.draws.map((d) => d.entry),
                 set);
    console.log(JSON.stringify({
      draws: graph.draws.map((d) => ({ entry: d.entry, formats: d.formats,
        depth: d.depthStencil
          ? [d.depthStencil.format, d.depthStencil.depthWriteEnabled,
             d.depthStencil.depthCompare] : null,
        reads: d.layout.bindGroupLayouts[1].entries.map(
          (e) => [e.binding, e.texture.sampleType]) })),
      bytes: graph.bytesPerPixel, textures: set.textures.length, passes }));
""")


@pytest.fixture(scope="module")
def js():
    if shutil.which("node") is None:
        pytest.skip("needs node")
    out = subprocess.run(
        ["node", "--input-type=module", "-e",
         _JS % ((REPO / "web/soar/passgraph.js").as_uri(),
                REPO / "web/soar/shader/manifest.json")],
        capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


class _Encoder:
    """Records what the Python graph encodes, as the JS stand-in does."""

    def __init__(self):
        self.passes = []

    def begin_render_pass(self, *, color_attachments, **_):
        self.passes.append({"draws": [], "reads": [], "writes": [
            [a["view"], [float(c) for c in a["clear_value"]]]
            for a in color_attachments]})
        return self

    def set_bind_group(self, i, group):
        self.passes[-1]["reads" if i == 1 else f"group{i}"] = group

    def set_pipeline(self, pipeline):
        self.passes[-1]["draws"].append([pipeline])

    def set_viewport(self, x, y, w, h, z0, z1):
        self.passes[-1]["draws"][-1] += [z0, z1]

    def set_scissor_rect(self, *_):
        pass

    draw = end = lambda self, *_: None


class _Texture:
    def __init__(self, fmt):
        self.fmt = fmt

    def create_view(self):
        return self.fmt


class _Device:
    def create_bind_group_layout(self, *, entries):
        return entries

    def create_pipeline_layout(self, *, bind_group_layouts):
        return bind_group_layouts

    def create_bind_group(self, *, layout, entries):
        return [[e["binding"], e["resource"]] for e in entries]

    def create_texture(self, *, format, **_):
        return _Texture(format)


def test_both_hosts_run_the_same_passes(js):
    import wgpu
    graph = PassGraph(_Device(), wgpu, "city", "scene", "table")
    draws = [{
        "entry": s["entry"], "formats": list(s["formats"]),
        "depth": s["depth_stencil"] and [
            s["depth_stencil"][k] for k in (
                "format", "depth_write_enabled", "depth_compare")],
        "reads": [[e["binding"], e["texture"]["sample_type"]]
                  for e in s["layout"][1]]}
        for s in graph.pipeline_specs.values()]
    assert js["draws"] == draws
    textures = graph.make_targets((8, 4))
    enc = _Encoder()
    graph.encode(enc, "scene", "table",
                 {k: s["entry"] for k, s in graph.pipeline_specs.items()},
                 textures, graph.bind(textures), (8, 4))
    assert js["passes"] == enc.passes
    assert js["textures"] == sum("over" not in t for t in TARGETS.values())


def test_the_surface_passes_do_not_ask_whether_the_picture_is_tone_mapped():
    """They are the city's longest compile, and one set of them serves the
    frame and the exposure meter: what differs between the two they read from
    the block (city_picture_shown). A TONE_MAP in any of their code would draw
    the meter's picture as the frame's, with no error. fs_main's own cloud
    layer is not one of these passes."""
    city = shader.SHADER_DIR / "city"
    asks = sorted(
        str(path.relative_to(city)) for path in city.rglob("*.wgsl")
        if re.search(r"\bTONE_MAP\b", re.sub(r"//[^\n]*", "", path.read_text())))
    assert asks == ["cloudlayer.wgsl"]
