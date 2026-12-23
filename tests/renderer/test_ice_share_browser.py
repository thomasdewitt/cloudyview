"""The shares of ice and rain as the browser loads them, read back from the GPU.

tests/app/test_ice_share_parity.py holds the rule (web/soar/iceshare.js) to
Python's under node. This runs what carries it to the card, in a real Chrome
(tools/ice_share_parity.mjs): the ingest worker's second pass over a dropped
netCDF file, and the demo loader on an ice.bin.gz and a rain.bin.gz as the
prebake writes them; each with rain and without.

The file's cloud starts at an odd level, so the blocks, which are counted
from the floor of the z crop, do not fall on the file's own pairs of levels;
its axes are odd; and its rows are narrower than a texture copy's alignment.

Needs node and a Chrome with a DevTools port (CLOUDYVIEW_CDP_PORT, default
9333) and a hardware WebGPU adapter. Without them it does not run, and the run
says so (tests/chrome.py).
"""

import base64
import gzip
import json

import numpy as np
import pytest
import xarray as xr

from cloudyview import ice_share, optical_depth
from tests import chrome

SHAPE = (35, 29, 23)
CLOUD = (5, 18)                 # the first and last cloudy level of the file


def water():
    """Liquid, ice and rain in g/kg, (x, y, z), and the levels' heights in m.
    Some rain falls where there is no cloud."""
    rng = np.random.default_rng(7)
    cloud = rng.uniform(size=SHAPE) < 0.2
    cloud[..., :CLOUD[0]] = cloud[..., CLOUD[1] + 1:] = False
    cloud[3, 3, list(CLOUD)] = True
    kind = rng.integers(0, 3, SHAPE)        # liquid, ice, or both
    q = rng.uniform(0.01, 2.0, (3, *SHAPE)).astype(np.float32)
    lwc = np.where(cloud & (kind != 1), q[0], 0).astype(np.float32)
    iwc = np.where(cloud & (kind != 0), q[1], 0).astype(np.float32)
    raining = rng.uniform(size=SHAPE) < 0.2
    raining[..., :CLOUD[0]] = raining[..., CLOUD[1] + 1:] = False
    rwc = np.where(raining, q[2], 0).astype(np.float32)
    return lwc, iwc, rwc, 300.0 + 100.0 * np.arange(SHAPE[2])


def python_shares(lwc, iwc, rwc, z):
    """As tools/prebake_demos.py bake_shares takes them; `rwc` None without rain."""
    rho = optical_depth.air_density(z)
    ice = (float(optical_depth.ice_mass_extinction(30.0))
           * iwc.astype(np.float64)) * rho
    liquid = (float(optical_depth.liquid_mass_extinction(10.0))
              * lwc.astype(np.float64)) * rho
    if rwc is None:
        return ice_share.ice_share(liquid + ice, ice)
    rain = optical_depth.rain_extinction(rwc.astype(np.float64) * rho)
    return ice_share.shares_texels(*(
        ice_share.ice_share(liquid + ice + rain, part) for part in (ice, rain)),
        lwc.shape)


def b64(raw) -> str:
    return base64.b64encode(raw).decode()


def texels(got):
    return np.frombuffer(base64.b64decode(got["data"]),
                         np.uint8).reshape(got["shape"])


@pytest.fixture(scope="module")
def loaded(tmp_path_factory):
    chrome.needed()
    work = tmp_path_factory.mktemp("ice")
    lwc, iwc, rwc, z = water()
    metres = {"units": "m"}
    files = []
    for name, more in (("ice.nc", {}), ("rain.nc", {"QR": rwc})):
        xr.Dataset(
            {name: (("z", "y", "x"), q.transpose(2, 1, 0), {"units": "g/kg"})
             for name, q in {"QC": lwc, "QI": iwc, **more}.items()},
            coords={"x": ("x", 100.0 * np.arange(SHAPE[0]), metres),
                    "y": ("y", 100.0 * np.arange(SHAPE[1]), metres),
                    "z": ("z", z, metres)}).to_netcdf(work / name)
        files.append({"name": name, "data": b64((work / name).read_bytes())})
    ice, rain = np.random.default_rng(8).integers(
        0, 256, (2, *ice_share.coarse_shape(SHAPE)), dtype=np.uint8)

    def part(share, **changed):
        return {"shape": list(share.shape), "data": b64(gzip.compress(share.tobytes())),
                "voxelsPerValue": ice_share.VOXELS_PER_VALUE, **changed}
    source = {"kind": "demo", "shape": list(SHAPE), "ice": part(ice), "rain": None}
    (work / "in.json").write_text(json.dumps({
        "files": files,
        "demos": [source, {**source, "rain": part(rain)},
                  {**source, "ice": None, "rain": part(rain)}],
        "refused": [{**source, "ice": part(ice, shape=list(SHAPE))},
                    {**source, "ice": part(ice, voxelsPerValue=1)},
                    {**source, "rain": part(rain, shape=list(SHAPE))}]}))
    chrome.run_tool("ice_share_parity.mjs", "--input", work / "in.json",
                    "--output", work / "out.json", timeout=300)
    return (lwc, iwc, rwc, z), (ice, rain), json.loads(
        (work / "out.json").read_text())


@pytest.mark.parametrize("raining", [False, True])
def test_a_dropped_file_gives_pythons_shares(loaded, raining):
    (lwc, iwc, rwc, z), _, got = loaded
    file = got["files"][int(raining)]
    lo, hi = file["zCrop"]
    assert (lo, hi) == CLOUD
    band = slice(lo, hi + 1)
    want = python_shares(lwc[..., band], iwc[..., band],
                         rwc[..., band] if raining else None, z[band])
    have = texels(file)
    assert have.shape == want.shape
    # The two hosts' mass extinctions differ in their last bits (float32 in
    # Python), so a share halfway between two steps may round either way.
    off = np.abs(have.astype(int) - want.astype(int))
    assert off.max() <= 1 and np.mean(off > 0) < 0.01


def test_a_demos_shares_reach_the_card_as_written(loaded):
    """But for the rain's cut where the two would be more than the whole, as
    Python cuts it (these are random, so half of them would)."""
    _, (ice, rain), got = loaded
    alone, both, dry = got["demos"]
    np.testing.assert_array_equal(texels(alone), ice)
    np.testing.assert_array_equal(texels(both),
                                  ice_share.shares_texels(ice, rain, SHAPE))
    np.testing.assert_array_equal(texels(dry),
                                  ice_share.shares_texels(None, rain, SHAPE))


def test_an_ice_block_that_does_not_fit_is_refused_with_words(loaded):
    _, _, got = loaded
    assert all(m and "prebake_demos.py --shares-only" in m
               for m in got["refused"]), got["refused"]
