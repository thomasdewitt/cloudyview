"""web/soar/fieldbricks.js, the browser's twin of cloudyview/soar/fieldbricks.py:
the same bricks used, the same index and the same atlas, byte for byte, and
the same rule. Run under node: nothing in it touches the GPU."""
import json
import re
import shutil
import subprocess
import textwrap

import numpy as np
import pytest

from cloudyview.soar import fieldbricks as fb
from tests.conftest import REPO

SOAR = REPO / "web" / "soar"
pytestmark = pytest.mark.skipif(shutil.which("node") is None,
                                reason="needs node")

_JS = textwrap.dedent("""
    import fs from "node:fs";
    import * as F from "%s";
    const [dir, shapeText] = process.argv.slice(-2);
    const shape = JSON.parse(shapeText);
    const [nx, ny, nz] = shape;
    const raw = fs.readFileSync(dir + "/field.bin");
    const sigma = new Uint16Array(raw.buffer.slice(
      raw.byteOffset, raw.byteOffset + raw.byteLength));
    const asked = [];
    const plane = (ix) => {
      asked.push(ix);
      return sigma.subarray(ix * ny * nz, (ix + 1) * ny * nz);
    };
    const { used, count, share } = F.occupancy(shape, plane);
    const { atlas, index } = F.brickIndex(used, count, 2048);
    const side = F.BRICK_SIDE;
    const [ax, ay, az] = atlas;
    const layer = side * ay * side * az * side;
    const whole = new Uint16Array(ax * layer);
    const layers = [];
    asked.length = 0;
    for (const { x, data } of F.atlasLayers(shape, plane, used, atlas)) {
      if (data.length !== layer) throw new Error("a layer of " + data.length);
      whole.set(data, x * layer);
      layers.push(x);
    }
    const write = (name, a) => fs.writeFileSync(
      dir + "/" + name, new Uint8Array(a.buffer, a.byteOffset, a.byteLength));
    write("used.bin", used); write("index.bin", index); write("atlas.bin", whole);
    console.log(JSON.stringify({ count, share, atlas, layers, asked }));
""") % (SOAR / "fieldbricks.js").as_uri()


def _lumps(shape, seed, lumps):
    rng = np.random.default_rng(seed)
    s = np.zeros(shape, np.float16)
    for _ in range(lumps):
        c = [int(rng.integers(0, n)) for n in shape]
        box = tuple(slice(max(0, k - 4), k + 4) for k in c)
        s[box] = rng.random(s[box].shape).astype(np.float16) + 0.1
    # The corners, where the wrap and the last level are read, and the
    # smallest half there is.
    s[0, 0, 0] = 0.7
    s[-1, -1, -1] = 0.9
    s[shape[0] // 2, shape[1] // 2, shape[2] // 2] = np.float16(2.0 ** -24)
    return s


@pytest.mark.parametrize("shape, lumps", [
    ((48, 33, 21), 5), ((64, 48, 17), 5), ((32, 32, 32), 5),
    # An axis shorter than a brick, sides a voxel over whole bricks, and
    # enough bricks for several layers of the atlas.
    ((20, 7, 40), 2), ((65, 49, 33), 8), ((130, 96, 70), 60)])
def test_the_browser_packs_what_python_packs(tmp_path, shape, lumps):
    s = _lumps(shape, sum(shape), lumps)
    (tmp_path / "field.bin").write_bytes(s.tobytes())
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", _JS, "--", str(tmp_path),
         json.dumps(shape)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-2000:]
    js = json.loads(proc.stdout)

    used = fb.occupancy(s)
    atlas, index = fb.pack(s, used)
    read = lambda name, kind: np.frombuffer(
        (tmp_path / name).read_bytes(), kind)
    assert js["count"] == used.sum()
    assert js["share"] == used.mean()
    assert np.array_equal(read("used.bin", np.uint8).reshape(used.shape), used)
    assert tuple(js["atlas"]) == fb.atlas_counts(int(used.sum()))
    assert np.array_equal(read("index.bin", np.uint32).reshape(index.shape),
                          index)
    assert read("atlas.bin", np.uint16).tobytes() == atlas.tobytes()
    # In order, and perhaps not all of them: atlas_counts can leave its last
    # layer with no brick in it, which stays zero.
    assert js["layers"] == list(range(len(js["layers"])))
    assert len(js["layers"]) in (js["atlas"][0], js["atlas"][0] - 1)


def _js_value(expression):
    proc = subprocess.run(
        ["node", "--input-type=module", "-e",
         'import * as F from "%s"; console.log(JSON.stringify(%s));'
         % ((SOAR / "fieldbricks.js").as_uri(), expression)],
        capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-2000:]
    return json.loads(proc.stdout)


def test_the_rule_and_the_numbers_are_pythons():
    above = float(np.nextafter(fb.BRICKS_USED_MAX, 1.0))
    js = _js_value("[F.BRICK_VOXELS, F.EMPTY, F.BRICKS_USED_MAX, "
                   "F.storeAsBricks(0), F.storeAsBricks(F.BRICKS_USED_MAX), "
                   f"F.storeAsBricks({above!r}), F.storeAsBricks(1)]")
    assert js == [fb.BRICK_VOXELS, fb.EMPTY, fb.BRICKS_USED_MAX,
                  True, True, False, False]
    # And the shader's.
    from cloudyview.soar import shader
    text = (shader.SHADER_DIR / "fieldbricks.wgsl").read_text()
    assert int(re.search(r"FIELD_BRICK_VOXELS: i32 = (\d+);", text)[1]) \
        == fb.BRICK_VOXELS
    assert int(re.search(r"FIELD_BRICK_EMPTY: u32 = (0x\w+)u;", text)[1], 16) \
        == fb.EMPTY


def test_no_bricks_and_too_many_are_refused():
    for used, limit, words in (("new Uint8Array(8)", 2048, "no extinction"),
                               ("new Uint8Array(4096).fill(1)", 256,
                                "texture limit of 256")):
        proc = subprocess.run(
            ["node", "--input-type=module", "-e",
             'import * as F from "%s"; const u = %s;'
             "F.brickIndex(u, u.reduce((a, v) => a + v, 0), %d);"
             % ((SOAR / "fieldbricks.js").as_uri(), used, limit)],
            capture_output=True, text=True)
        assert proc.returncode != 0 and words in proc.stderr
