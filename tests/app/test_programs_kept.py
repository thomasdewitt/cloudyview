"""Soar's pipelines are compiled once for a graphics device and kept
(web/soar/renderer/programs.js), and the night city's are begun before there is
a cloud field. On a stand-in device, with the shader's own source."""

import json
import shutil
import subprocess
import textwrap

import pytest

from tests.conftest import REPO

_JS = textwrap.dedent("""
    import { readFileSync } from "node:fs";
    import * as S from "%(soar)s/shader.js";
    import { programsOf } from "%(soar)s/renderer/programs.js";
    globalThis.GPUShaderStage = { FRAGMENT: 2, COMPUTE: 4 };
    console.error = () => {};
    const dir = "%(shader)s/";
    const manifest = JSON.parse(readFileSync(dir + "manifest.json", "utf8"));
    const shaders = {}, graphs = { city: manifest.surfaces.city };
    for (const s of Object.keys(manifest.surfaces)) {
      shaders[s] = S.assembleShader(manifest, Object.fromEntries(
        S.shaderFiles(manifest, s).map((f) => [f, readFileSync(dir + f, "utf8")])), s);
    }
    const made = [];
    let fails = false;
    const device = {
      createBindGroupLayout: (d) => d, createPipelineLayout: (d) => d,
      createShaderModule: (d) => ({ ...d, getCompilationInfo: async () => ({
        messages: fails ? [{ type: "error", lineNum: 3, linePos: 4, message: "no such thing" }]
                        : [] }) }),
      createRenderPipelineAsync: async (d) => {
        made.push(d.fragment.entryPoint);
        if (fails) throw new Error("invalid module");
        return { entry: d.fragment.entryPoint, code: d.fragment.module.code };
      },
      createComputePipelineAsync: async (d) => {
        made.push(d.compute.entryPoint);
        if (fails) throw new Error("invalid module");
        return {};
      },
    };
    const spec = { surface: "city", periodic: true, nested: false, toneMap: true,
      lightCache: false, motionGuide: true, aheadMarch: true, fineGradient: true,
      unevenLevels: false, fieldBricks: true };
    const take = () => made.splice(0).sort();
    const rest = () => new Promise((ok) => setTimeout(ok, 0));
    const out = {};

    const p = programsOf(device, shaders, graphs);
    out.kept = programsOf(device, shaders, graphs) === p;
    p.warmCity();
    out.warm = take();
    p.warmCity();
    out.warmAgain = take();
    out.asked = p.counts;
    await rest();
    out.done = p.counts;

    // A field: the wet street's program alone is left, once for its form.
    const draw = await Promise.all(p.cityPipelines(spec));
    out.order = draw.map((x) => x.entry);
    out.forField = take();
    await Promise.all(p.cityPipelines({ ...spec, lightCache: true, toneMap: false }));
    out.otherLight = take();
    await Promise.all(p.cityPipelines({ ...spec, fieldBricks: false }));
    out.otherForm = take();
    out.switched = draw[out.order.indexOf("fs_city_mirror")].code
      .includes("const FIELD_BRICKS: bool = true;");

    // One that fails says what the compiler said, and says it again until the
    // next field asks afresh.
    fails = true;
    const say = async () => { try { await p.pipeline("fs_main", "rgba16float", spec); return "built"; }
                              catch (err) { return err.message; } };
    out.failed = await say();
    take();
    fails = false;
    out.stillFailed = await say();
    out.askedMeanwhile = take();
    p.tryAgain();
    out.afresh = await say();

    // So does the table's, on a device that has none yet.
    fails = true;
    const q = programsOf({ ...device }, shaders, graphs);
    const table = async () => { try { await q.table(); return "built"; }
                                catch (err) { return err.message; } };
    out.table = [await table()];
    fails = false;
    out.table.push(await table());
    process.stdout.write(JSON.stringify(out));
""")


@pytest.fixture(scope="module")
def got():
    if shutil.which("node") is None:
        pytest.skip("needs node")
    out = subprocess.run(
        ["node", "--input-type=module", "-e",
         _JS % {"soar": (REPO / "web/soar").as_uri(),
                "shader": REPO / "web/soar/shader"}],
        capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def _draws():
    city = json.loads((REPO / "web/soar/shader/manifest.json").read_text())[
        "surfaces"]["city"]
    return [d["entry"] for p in city["passes"] for d in p["draws"]]


def test_the_city_is_begun_without_a_field(got):
    """All of it but the one pass that sees the clouds, each once."""
    alone = set(_draws()) - {"fs_city_mirror"}
    assert got["warm"] == sorted([*alone, "cs_city_table", "cs_city_tops"])
    assert got["warmAgain"] == []
    assert got["asked"] == [0, len(alone)] and got["done"] == [len(alone)] * 2


def test_a_field_compiles_what_no_field_before_it_did(got):
    assert got["kept"]
    assert got["order"] == _draws()
    assert got["forField"] == ["fs_city_mirror"] and got["switched"]
    assert got["otherLight"] == []
    assert got["otherForm"] == ["fs_city_mirror"]


def test_a_failure_carries_the_compilers_words_and_is_kept(got):
    assert "invalid module" in got["failed"]
    assert "line 3:4 — no such thing" in got["failed"]
    assert got["stillFailed"] == got["failed"] and got["askedMeanwhile"] == []
    assert got["afresh"] == "built"
    failed, afresh = got["table"]
    assert "invalid module" in failed and "line 3:4 — no such thing" in failed
    assert afresh == "built"
