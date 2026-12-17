"""web/soar/levels.js against cloudyview/levels.py, under node.

The browser builds the height table the shaders read (bindings 9 and 10)
itself, from the levels the loader or the demo hands it; the two hosts must
build the same bytes, or a field flown in soar and rendered by glimpse would
put its cloud at different heights. No GPU. Skips without node.
"""

import base64
import json
import os
import shutil
import subprocess
import textwrap

import numpy as np
import pytest

from cloudyview import levels
from cloudyview.soar import renderer

from tests.conftest import REPO
from tests.library.test_levels import grids

LEVELS_JS = REPO / "web" / "soar" / "levels.js"

pytestmark = pytest.mark.skipif(shutil.which("node") is None,
                                reason="needs node")


def run_node(body: str, payload):
    js = (f'import * as L from "{LEVELS_JS.as_uri()}";\n'
          'import { readFileSync } from "node:fs";\n'
          'const INPUT = JSON.parse(readFileSync(process.env.INPUT_FILE, '
          '"utf8"));\n' + textwrap.dedent(body))
    path = REPO / "temp" / f"levels_js_{os.getpid()}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(payload))
    try:
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", js], capture_output=True,
            text=True, cwd=REPO, env={**os.environ, "INPUT_FILE": str(path)})
    finally:
        path.unlink()
    if proc.returncode != 0:
        pytest.fail(f"node failed:\n{proc.stderr[-3000:]}")
    return json.loads(proc.stdout)


def test_the_constants_are_pythons():
    got = run_node("""
        console.log(JSON.stringify([L.EVEN_TOLERANCE, L.TABLE_WIDTH,
                                    L.BINS_PER_THINNEST]));
    """, None)
    assert got == [levels.EVEN_TOLERANCE, levels.TABLE_WIDTH,
                   levels.BINS_PER_THINNEST]


def test_the_tables_are_the_same_bytes():
    cases = {k: v.tolist() for k, v in grids().items()}
    # A float32-rounded grid, as a demo's meta.json carries one.
    cases["float32"] = [float(np.float32(v)) for v in
                        30000.0 + np.cumsum(np.linspace(40.0, 90.0, 50))]
    got = run_node("""
        const out = {};
        for (const [k, z] of Object.entries(INPUT)) {
          const t = L.heightTable(z);
          out[k] = [t.width, t.rows,
                    Buffer.from(t.data.buffer).toString("base64")];
        }
        console.log(JSON.stringify(out));
    """, cases)
    for name, z in cases.items():
        want = levels.height_table(z)
        width, rows, data = got[name]
        assert (rows, width) == want.shape[:2], name
        assert base64.b64decode(data) == want.tobytes(), name


def test_the_level_arithmetic_is_pythons():
    z = grids()["dales"]
    bottom, top = levels.box_z(z)
    g = np.linspace(-0.5, z.size - 0.5, 301)
    h = np.linspace(bottom, top, 301)
    got = run_node("""
        const { z, g, h } = INPUT;
        console.log(JSON.stringify({
          box: L.boxZ(z), thinnest: L.thinnest(z),
          heightAt: g.map((v) => L.heightAt(z, v)),
          coordZ: h.map((v) => L.coordZ(z, v)),
          bricks: L.brickHeights(z, 4, 23),
          even: L.evenLevels(16, 100.0, 900.0),
        }));
    """, {"z": z.tolist(), "g": g.tolist(), "h": h.tolist()})
    assert got["box"] == list(levels.box_z(z))
    assert got["thinnest"] == levels.thinnest(z)
    assert got["heightAt"] == levels.height_at(z, g).tolist()
    assert got["coordZ"] == levels.coord_z(z, h).tolist()
    assert got["bricks"] == levels.brick_heights(z, 4, 23).tolist()
    assert got["even"] == levels.even_levels(16, 100.0, 900.0).tolist()


def test_the_step_voxel_is_the_renderers():
    cases = [((64, 48, 40), (0.0, 0.0, 35.0), (6400.0, 4800.0, 4035.0)),
             ((64, 64, 400), (0.0, 0.0, 0.0), (3200.0, 3200.0, 4000.0)),
             ((10, 30, 7), (-5.0, 3.0, 1.0), (95.0, 33.0, 3001.0))]
    got = run_node("""
        console.log(JSON.stringify(INPUT.map(([s, lo, hi]) =>
          [L.stepVoxel(s, lo, hi, false), L.stepVoxel(s, lo, hi, true)])));
    """, cases)
    for (shape, lo, hi), (even, uneven) in zip(cases, got):
        box = np.subtract(hi, lo)
        assert even == renderer.step_voxel(box, shape, False)
        assert uneven == renderer.step_voxel(box, shape, True)


def test_evenness_and_the_box_are_judged_as_in_python():
    rng = np.random.default_rng(5)
    cases = []
    for k in range(300):
        n = int(rng.integers(2, 40))
        dz = float(rng.uniform(5.0, 200.0))
        z = float(rng.uniform(-100.0, 3000.0)) + (np.arange(n) + 0.5) * dz
        z += rng.normal(0.0, dz * 10 ** rng.uniform(-6, -2), n)
        bottom, top = levels.box_z(z)
        if k % 7 == 0:
            bottom -= float(rng.uniform(0.0, dz))
        cases.append((z.tolist(), bottom, top))
    cases.append(([575.0, 525.0, 625.0], 500.0, 650.0))
    cases.append(([525.0], 500.0, 550.0))
    got = run_node("""
        const out = INPUT.map(([z, bottom, top]) => {
          let even;
          try { even = L.isEven(z); } catch (e) { return [e.message, null]; }
          try { L.checkBox(z, bottom, top, z.length); return [even, "ok"]; }
          catch (e) { return [even, e.message]; }
        });
        console.log(JSON.stringify(out));
    """, cases)
    verdicts = []
    for (z, bottom, top), (even, box) in zip(cases, got):
        try:
            want_even = levels.is_even(z)
        except ValueError as e:
            assert str(e).split(";")[0] in even
            continue
        assert even == want_even, z
        try:
            levels.check_box(z, bottom, top, len(z))
            assert box == "ok"
        except ValueError:
            assert "half a layer" in box
        verdicts.append((even, box == "ok"))
    assert sum(e for e, _ in verdicts) > 50
    assert sum(not e for e, _ in verdicts) > 50
    assert sum(not ok for _, ok in verdicts) > 20
