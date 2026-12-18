"""The ice's share as the browser loads it, read back from the GPU.

tests/app/test_ice_share_parity.py holds the rule (web/soar/iceshare.js) to
Python's under node. This runs what carries it to the card, in a real Chrome
(tools/ice_share_parity.mjs): the ingest worker's second pass over a dropped
netCDF file, and the demo loader on an ice.bin.gz as the prebake writes one.

The file's cloud starts at an odd level, so the blocks, which are counted
from the floor of the z crop, do not fall on the file's own pairs of levels;
its axes are odd; and its rows are narrower than a texture copy's alignment.

Skips without node, a Chrome with a DevTools port (CLOUDYVIEW_CDP_PORT,
default 9333) or a hardware WebGPU adapter.
"""

import base64
import gzip
import json
import os
import shutil
import subprocess
import urllib.request

import numpy as np
import pytest
import xarray as xr

from cloudyview import ice_share, optical_depth
from tests.conftest import REPO

CDP_PORT = os.environ.get("CLOUDYVIEW_CDP_PORT", "9333")
SHAPE = (35, 29, 23)
CLOUD = (5, 18)                 # the first and last cloudy level of the file


def _cdp_reachable() -> bool:
    try:
        urllib.request.urlopen(
            f"http://127.0.0.1:{CDP_PORT}/json/version", timeout=1).read()
        return True
    except OSError:
        return False


def water():
    """Liquid and ice in g/kg, (x, y, z), and the levels' heights in m."""
    rng = np.random.default_rng(7)
    cloud = rng.uniform(size=SHAPE) < 0.2
    cloud[..., :CLOUD[0]] = cloud[..., CLOUD[1] + 1:] = False
    cloud[3, 3, list(CLOUD)] = True
    kind = rng.integers(0, 3, SHAPE)        # liquid, ice, or both
    q = rng.uniform(0.01, 2.0, (2, *SHAPE)).astype(np.float32)
    lwc = np.where(cloud & (kind != 1), q[0], 0).astype(np.float32)
    iwc = np.where(cloud & (kind != 0), q[1], 0).astype(np.float32)
    return lwc, iwc, 300.0 + 100.0 * np.arange(SHAPE[2])


def python_share(lwc, iwc, z):
    """As tools/prebake_demos.py bake_ice takes it."""
    rho = optical_depth.air_density(z)
    ice = (float(optical_depth.ice_mass_extinction(30.0))
           * iwc.astype(np.float64)) * rho
    liquid = (float(optical_depth.liquid_mass_extinction(10.0))
              * lwc.astype(np.float64)) * rho
    return ice_share.ice_share(liquid + ice, ice)


def b64(raw) -> str:
    return base64.b64encode(raw).decode()


def texels(got):
    return np.frombuffer(base64.b64decode(got["data"]),
                         np.uint8).reshape(got["shape"])


@pytest.fixture(scope="module")
def loaded(tmp_path_factory):
    if shutil.which("node") is None:
        pytest.skip("needs node")
    if not _cdp_reachable():
        pytest.skip(f"no Chrome DevTools endpoint on port {CDP_PORT} "
                    "(see tools/tint_check.mjs for the Chrome command)")
    work = tmp_path_factory.mktemp("ice")
    lwc, iwc, z = water()
    metres = {"units": "m"}
    xr.Dataset(
        {name: (("z", "y", "x"), q.transpose(2, 1, 0), {"units": "g/kg"})
         for name, q in (("QC", lwc), ("QI", iwc))},
        coords={"x": ("x", 100.0 * np.arange(SHAPE[0]), metres),
                "y": ("y", 100.0 * np.arange(SHAPE[1]), metres),
                "z": ("z", z, metres)}).to_netcdf(work / "ice.nc")
    demo = np.random.default_rng(8).integers(
        0, 256, ice_share.coarse_shape(SHAPE), dtype=np.uint8)
    source = {"kind": "demo", "format": "r8unorm", "compression": "gzip",
              "shape": list(SHAPE), "iceShape": list(demo.shape),
              "voxelsPerValue": ice_share.VOXELS_PER_VALUE}
    (work / "in.json").write_text(json.dumps({
        "file": {"name": "ice.nc", "data": b64((work / "ice.nc").read_bytes())},
        "demo": {"source": source, "data": b64(gzip.compress(demo.tobytes()))},
        "refused": [{**source, "iceShape": None},
                    {**source, "voxelsPerValue": None},
                    {**source, "iceShape": list(SHAPE)}]}))
    proc = subprocess.run(
        ["node", str(REPO / "tools" / "ice_share_parity.mjs"),
         "--web", str(REPO / "web"), "--cdp", CDP_PORT,
         "--input", str(work / "in.json"), "--output", str(work / "out.json")],
        capture_output=True, text=True, timeout=300)
    if proc.returncode == 2:
        pytest.skip("the browser could not run: "
                    + (proc.stderr or proc.stdout).strip()[-400:])
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    return (lwc, iwc, z), demo, json.loads((work / "out.json").read_text())


def test_a_dropped_file_gives_pythons_share(loaded):
    (lwc, iwc, z), _, got = loaded
    lo, hi = got["file"]["zCrop"]
    assert (lo, hi) == CLOUD
    band = slice(lo, hi + 1)
    want = python_share(lwc[..., band], iwc[..., band], z[band])
    have = texels(got["file"])
    assert have.shape == want.shape
    # The two hosts' mass extinctions differ in their last bits (float32 in
    # Python), so a share halfway between two steps may round either way.
    off = np.abs(have.astype(int) - want.astype(int))
    assert off.max() <= 1 and np.mean(off > 0) < 0.01


def test_a_demos_share_reaches_the_card_as_written(loaded):
    _, demo, got = loaded
    np.testing.assert_array_equal(texels(got["demo"]), demo)


def test_an_ice_block_that_does_not_fit_is_refused_with_words(loaded):
    _, _, got = loaded
    assert all(m and "prebake_demos.py --ice-only" in m
               for m in got["refused"]), got["refused"]
