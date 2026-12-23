"""The browser makes the ice's share per block as the Python host does.

A file dropped on the browser gets its share from web/soar/iceshare.js (the
ingest worker's ice pass); a demo, witness and behold get it from
cloudyview/ice_share.py. The rule, block sums and their quantizing and the
fill of the empty blocks, is written twice, so this runs the JavaScript
under node on the fields the Python is given and asks for the same values.

The extinctions are whole multiples of 2^-10, so that every sum is exact in
float64 in any order: the two sides add the voxels in different orders, and
the test is of the rule, not of the rounding of one order against another.
The fields are chosen for the ways the rule goes wrong: odd axes (partial
blocks), axes one and two blocks long (where the lateral wrap meets itself),
cloud against the lateral faces and the top and bottom (z must not wrap),
and sparse cloud, where most empty blocks have no neighbour with cloud.

Skips when node is unavailable. Needs no GPU.
"""

import json
import shutil
import subprocess
import textwrap

import numpy as np
import pytest

from cloudyview import ice_share
from tests.conftest import REPO

ICESHARE_JS = REPO / "web" / "soar" / "iceshare.js"

pytestmark = pytest.mark.skipif(shutil.which("node") is None,
                                reason="needs node")

_JS = textwrap.dedent("""
    import { readFileSync } from "node:fs";
    import { BlockSums } from "%s";
    const { shape, sigma, ice, rain } = JSON.parse(
      readFileSync(process.env.FIELD_FILE, "utf8"));
    const sums = new BlockSums(shape);
    const [nx, ny, nz] = shape;
    // Voxel by voxel, z fastest, as the worker's tiles deliver them.
    for (let x = 0, i = 0; x < nx; x++)
      for (let y = 0; y < ny; y++)
        for (let z = 0; z < nz; z++, i++)
          sums.add(x, y, z, sigma[i], ice[i], rain ? rain[i] : 0);
    process.stdout.write(JSON.stringify(Array.from(sums.texels(rain !== null))));
""")


def _field(shape, cover, seed):
    rng = np.random.default_rng(seed)
    cloud = rng.uniform(size=shape) < cover
    sigma = np.where(cloud, rng.integers(1, 4096, shape), 0) / 1024.0
    phase = rng.choice([0.0, 1.0, 0.5, -1.0], size=shape)
    part = np.where(phase < 0, rng.uniform(size=shape), phase)
    ice = np.floor(sigma * 1024 * part) / 1024.0
    return sigma, ice


def _clouds_at_the_faces():
    sigma = np.zeros((9, 7, 6))
    ice = np.zeros_like(sigma)
    sigma[0, 3, 2] = ice[0, 3, 2] = 1.0           # ice on the x = 0 face
    sigma[3, 6, 3] = 1.0                          # liquid on the y face
    sigma[5, 2, 0] = ice[5, 2, 0] = 1.0           # ice at the bottom
    sigma[8, 0, 5] = 2.0                          # a corner, half ice
    ice[8, 0, 5] = 1.0
    return sigma, ice


CASES = {
    "odd, sparse": _field((9, 7, 11), 0.03, 1),
    "even, dense": _field((8, 6, 4), 0.6, 2),
    "one block across": _field((2, 1, 5), 0.4, 3),
    "two blocks across": _field((3, 4, 3), 0.2, 4),
    "single cloud voxels": _field((13, 12, 9), 0.004, 5),
    "at the faces": _clouds_at_the_faces(),
}


def _js_share(tmp_path, sigma, ice, rain=None):
    path = tmp_path / "field.json"
    path.write_text(json.dumps({"shape": list(sigma.shape),
                                "sigma": sigma.ravel().tolist(),
                                "ice": ice.ravel().tolist(),
                                "rain": None if rain is None
                                else rain.ravel().tolist()}))
    run = subprocess.run(
        ["node", "--input-type=module", "-e",
         _JS % ICESHARE_JS.as_uri()],
        capture_output=True, text=True, timeout=120,
        env={"FIELD_FILE": str(path), "PATH": shutil.os.environ["PATH"]})
    assert run.returncode == 0, run.stderr
    return np.array(json.loads(run.stdout), np.uint8).reshape(
        *ice_share.coarse_shape(sigma.shape), *(() if rain is None else (2,)))


@pytest.mark.parametrize("case", CASES)
def test_the_browser_and_python_make_the_same_share(tmp_path, case):
    sigma, ice = CASES[case]
    want = ice_share.ice_share(sigma, ice)
    got = _js_share(tmp_path, sigma, ice)
    bad = np.argwhere(got != want)
    assert bad.size == 0, (
        f"{len(bad)} of {want.size} values differ; first at block "
        f"{bad[0].tolist()}: browser {got[tuple(bad[0])]}, Python "
        f"{want[tuple(bad[0])]}")


def test_the_browser_and_python_pair_rain_with_ice_the_same(tmp_path):
    sigma, ice = CASES["even, dense"]
    rain = np.floor(1024 * (sigma - ice) * np.random.default_rng(9).uniform(
        size=sigma.shape)) / 1024.0
    want = ice_share.shares_texels(*(
        ice_share.ice_share(sigma, part) for part in (ice, rain)), sigma.shape)
    assert want[..., 1].any() and want.astype(int).sum(-1).max() == 255
    np.testing.assert_array_equal(_js_share(tmp_path, sigma, ice, rain), want)


def test_the_cases_exercise_the_fill():
    """The fill is what most needs holding equal, so the cases must reach
    every part of it: values filled from faces, edges and corners, across
    the seam, and empty blocks left at 0."""
    filled = across = left = 0
    for sigma, ice in CASES.values():
        total, part = ice_share.block_sums(
            lambda a, b: (sigma[a:b], ice[a:b]), sigma.shape)
        q = ice_share.share_of_sums(total, part)
        empty = total == 0
        filled += int(np.sum(empty & (q > 0)))
        left += int(np.sum(empty & (q == 0)))
    sigma, ice = CASES["at the faces"]
    q = ice_share.ice_share(sigma, ice)
    across = int(q[-1, 1, 0] == 255)              # from the x = 0 face
    assert filled > 50 and left > 50 and across == 1
