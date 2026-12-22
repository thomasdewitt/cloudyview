"""Where a parameter's words sit: structs.py and web/soar/structs.js, both of
which read it from the WGSL struct, held to each other over every struct a
host fills by name, and to WGSL's layout rules on one written for it. And
what each refuses. The browser half needs node."""

import json
import os
import shutil
import subprocess

import numpy as np
import pytest

from cloudyview.soar import shader
from cloudyview.soar.structs import struct_layout

from tests.conftest import REPO

FILLED = {"lightmarch": "LmParams", "lightbake": "LbParams",
          "pathtrace": "PathParams", "bricks": "BrParams"}

# Every placement rule once, with comments of both kinds, a comma in one, and
# no comma after the last member.
MADE_UP = """
struct Other { a: f32 };
struct Made {
    one: f32,            // word 0, then a gap: a vec2 starts on 8 bytes
    two: vec2<u32>,
    /* a vec3 starts on 16 bytes, and a scalar fills its fourth word */
    three: vec3<f32>, four: i32,
    five: vec4 < f32 >,
    six: vec3<f32>,
    // a vec3 after a vec3 starts on 16 bytes, leaving word 15 empty
    seven: vec3<u32>
};
"""
MADE_WORDS = {"one": (0, 1, "f32"), "two": (2, 2, "u32"),
              "three": (4, 3, "f32"), "four": (7, 1, "i32"),
              "five": (8, 4, "f32"), "six": (12, 3, "f32"),
              "seven": (16, 3, "u32")}


def run_node(body, payload):
    if shutil.which("node") is None:
        pytest.skip("needs node")
    js = (f'import {{ structLayout }} from '
          f'"{(REPO / "web" / "soar" / "structs.js").as_uri()}";\n'
          'import { readFileSync } from "node:fs";\n'
          'const INPUT = JSON.parse(readFileSync(0, "utf8"));\n'
          'const tried = (f) => { try { f(); return null; }\n'
          '                       catch (e) { return e.message; } };\n' + body)
    proc = subprocess.run(["node", "--input-type=module", "-e", js],
                          input=json.dumps(payload), capture_output=True,
                          text=True, cwd=REPO, env=os.environ)
    assert proc.returncode == 0, proc.stderr[-3000:]
    return json.loads(proc.stdout)


def words_of(layout):
    return {k: (m.word, m.count, m.kind) for k, m in layout.members.items()}


def test_wgsls_rules():
    made = struct_layout(MADE_UP, "Made")
    assert words_of(made) == MADE_WORDS
    assert made.nbytes == 80


def test_the_browser_reads_the_same_layouts():
    sources = {name: shader.assemble_program(program)
               for program, name in FILLED.items()}
    sources["Made"] = MADE_UP
    got = run_node("""
        console.log(JSON.stringify(Object.fromEntries(
          Object.entries(INPUT).map(([name, source]) => {
            const { members, nbytes } = structLayout(source, name);
            return [name, { members: Object.entries(members), nbytes }];
          }))));
    """, sources)
    for name, source in sources.items():
        want = struct_layout(source, name)
        assert [(k, (m["word"], m["count"], m["kind"]))
                for k, m in got[name]["members"]] \
            == list(words_of(want).items()), name
        assert got[name]["nbytes"] == want.nbytes, name


def test_packing_is_the_same_in_both():
    values = {"one": 0.1, "two": [3, 4294967295], "three": [1.5, -2.5, 1e-9],
              "four": -7, "five": [1, 2, 3, 4], "seven": [9, 8, 7]}
    later = {"three": [7.0, 8.0, 9.0], "four": 12}
    made = struct_layout(MADE_UP, "Made")
    block = made.pack(**values)
    assert made.read(block, "four") == -7
    assert made.read(block, "two").tolist() == [3, 4294967295]
    assert made.read(block, "six").tolist() == [0.0, 0.0, 0.0]
    first = block.view(np.uint32).tolist()
    made.write(block, **later)
    got = run_node("""
        const made = structLayout(INPUT.source, "Made");
        const block = made.pack(INPUT.values);
        const words = () => Array.from(new Uint32Array(block.buffer));
        const first = words();
        const read = [made.read(block, "four"), made.read(block, "two")];
        made.write(block, INPUT.later);
        console.log(JSON.stringify([first, words(), read]));
    """, {"source": MADE_UP, "values": values, "later": later})
    assert got == [first, block.view(np.uint32).tolist(),
                   [-7, [3, 4294967295]]]


REFUSED = [({"eight": 1.0}, "no member"), ({"three": [1.0, 2.0]}, "holds 3"),
           ({"one": [1.0, 2.0]}, "holds 1"), ({"four": 1.5}, "four"),
           ({"two": [1, -1]}, "two"), ({"two": [1, 4294967296]}, "two")]


def test_what_does_not_fit_is_refused_in_both():
    made = struct_layout(MADE_UP, "Made")
    for values, says in REFUSED:
        with pytest.raises((KeyError, ValueError), match=says):
            made.pack(**values)
    got = run_node("""
        const made = structLayout(INPUT.source, "Made");
        console.log(JSON.stringify(
          INPUT.refused.map((v) => tried(() => made.pack(v)))));
    """, {"source": MADE_UP, "refused": [v for v, _ in REFUSED]})
    for (values, says), message in zip(REFUSED, got):
        assert message is not None and says in message, (values, message)


@pytest.mark.parametrize("source, name", [
    (MADE_UP, "Missing"), (MADE_UP + MADE_UP, "Made"),
    ("struct Made { a: array<f32, 4>, };", "Made"),
    ("struct Made { a: mat3x3<f32>, };", "Made")])
def test_a_struct_it_cannot_read_is_refused_in_both(source, name):
    with pytest.raises(ValueError, match="struct " + name):
        struct_layout(source, name)
    got = run_node("""
        console.log(JSON.stringify(
          tried(() => structLayout(INPUT.source, INPUT.name))));
    """, {"source": source, "name": name})
    assert got is not None and f"struct {name}" in got
