"""Each of soar's programs is compiled from the code it reaches and no more
(web/soar/shader.js), and once for every specialization it cannot tell apart.

The night city is thirty programs out of a megabyte of source. When each was
handed all of it, the city took a visitor's browser 13 to 18 s to start, and
35 s where programs compile one after another (2026-12-22,
benchmarking/2026-12-22-city-compile). Two things keep it short, and neither
shows in a picture when it is lost:

  - a shading program holds its own class's code alone. A function shared by
    all, told the class by a constant, puts every class in every program;
  - switchesRead says which switches an entry point reads. One it leaves out
    would compile the wrong program, one too many the same program twice.

Needs node, and no GPU.
"""

import json
import re
import shutil
import subprocess
import textwrap

import pytest

from tests.conftest import REPO

_JS = textwrap.dedent("""
    import { readFileSync } from "node:fs";
    import * as S from "%s";
    const dir = "%s/";
    const manifest = JSON.parse(readFileSync(dir + "manifest.json", "utf8"));
    const spec = { periodic: true, nested: true, toneMap: true, lightCache: true,
      motionGuide: true, aheadMarch: true, fineGradient: true,
      unevenLevels: true, fieldBricks: true };
    const switches = S.specializeShader("", spec).match(/(?<=const )\\w+/g);
    const out = { switches, surfaces: {} };
    for (const surface of Object.keys(manifest.surfaces)) {
      const files = S.shaderFiles(manifest, surface);
      const source = S.assembleShader(manifest, Object.fromEntries(
        files.map((f) => [f, readFileSync(dir + f, "utf8")])), surface);
      const all = S.declarationsOf(source);
      const entries = {};
      for (const [, entry] of source.matchAll(/^fn ((?:fs|cs|vs)_\\w+)/gm)) {
        const text = S.only(all, [entry]);
        entries[entry] = { says: S.switchesRead(entry), size: text.length,
          functions: [...text.matchAll(/\\bfn (\\w+)/g)].map((m) => m[1]),
          reads: switches.filter((s) => new RegExp(`\\\\b${s}\\\\b`).test(text)) };
      }
      out.surfaces[surface] = { entries, names: all.map((d) => d.name),
        size: all.reduce((n, d) => n + d.text.length, 0) };
    }
    process.stdout.write(JSON.stringify(out));
""")

# specializeShader's names for the shader's switches.
_SWITCH = {"periodic": "PERIODIC_DOMAIN", "nested": "NESTED",
           "toneMap": "TONE_MAP", "lightCache": "LIGHT_CACHE",
           "motionGuide": "MOTION_GUIDE", "aheadMarch": "AHEAD_MARCH",
           "fineGradient": "FINE_GRADIENT", "unevenLevels": "UNEVEN_LEVELS",
           "fieldBricks": "FIELD_BRICKS", "directTau": "DIRECT_TAU"}


@pytest.fixture(scope="module")
def got():
    if shutil.which("node") is None:
        pytest.skip("needs node")
    out = subprocess.run(
        ["node", "--input-type=module", "-e",
         _JS % ((REPO / "web/soar/shader.js").as_uri(),
                REPO / "web/soar/shader")],
        capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def _entries(got):
    for surface, s in got["surfaces"].items():
        for name, entry in s["entries"].items():
            yield surface, name, entry


def test_every_declaration_is_found(got):
    """What the source is cut into is what its text declares, each once."""
    for surface, s in got["surfaces"].items():
        assert None not in s["names"], "a declaration without a name was cut"
        assert len(set(s["names"])) == len(s["names"])
        text = REPO / "cloudyview/soar/shader"
        manifest = json.loads((text / "manifest.json").read_text())
        files = manifest["core"] + manifest["surfaces"][surface]["files"]
        declared = {n for f in files for n in re.findall(
            r"^(?:fn|struct|const|override|alias)\s+(\w+)",
            (text / f).read_text(), re.M)}
        assert declared <= set(s["names"])


def test_an_entry_point_reads_the_switches_it_is_said_to(got):
    assert set(got["switches"]) == set(_SWITCH.values())
    said = 0
    for surface, name, entry in _entries(got):
        if entry["says"] is None:
            continue
        said += 1
        assert {_SWITCH[s] for s in entry["says"]} == set(entry["reads"]), (
            f"{surface} {name}: shader.js switchesRead is not what its code reads")
    assert said > 25


def test_a_shading_program_holds_its_own_class_alone(got):
    shaders = {
        "city_shade_ground", "city_shade_facade", "city_shade_roof",
        "city_shade_relief", "cc_skyway_shade", "cc_rooftopworks_shade",
        "cc_skybridges_shade", "cc_streetlife_shade", "cc_manholesteam_shade",
        "cc_industry_shade", "cc_streetfurniture_shade"}
    city = got["surfaces"]["city"]
    seen = set()
    for name, entry in city["entries"].items():
        if not re.match(r"fs_city_(shade|mirror)_", name):
            continue
        own = shaders & set(entry["functions"])
        assert len(own) == (0 if name == "fs_city_mirror_adds" else 1), (
            f"{name} holds the code of {sorted(own)}")
        seen |= own
    assert seen == shaders


def test_a_program_is_a_part_of_the_source(got):
    """The largest, the facade's relief, is under half of the city."""
    for _, name, entry in _entries(got):
        if name.startswith("fs_city_"):
            assert entry["size"] < 0.5 * got["surfaces"]["city"]["size"], name
