"""How the browser's loaders put a field on the card: as one texture of every
voxel, or as its bricks that hold cloud, read back from the GPU.

tests/app/test_fieldbricks_js.py holds the packer (web/soar/fieldbricks.js)
to Python's under node. This runs what carries it to the card, in a real
Chrome (tools/field_loaders_parity.mjs): the ingest worker on a dropped
netCDF file, whose form the rule decides, and the demo loader on a bricked
demo's files, whose form the file says.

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
import zlib

import numpy as np
import pytest
import xarray as xr

from cloudyview import optical_depth
from cloudyview.soar import fieldbricks
from tests.conftest import REPO

CDP_PORT = os.environ.get("CLOUDYVIEW_CDP_PORT", "9333")
SHAPE = (70, 50, 60)
BAND = (5, 50)                  # the file's first and last cloudy levels


def _cdp_reachable() -> bool:
    try:
        urllib.request.urlopen(
            f"http://127.0.0.1:{CDP_PORT}/json/version", timeout=1).read()
        return True
    except OSError:
        return False


def lumps(shape, seed, count, low, high):
    """Cubes of noise in clear air, between two levels, and the corners of
    that band, where the wrap and the last level are read."""
    rng = np.random.default_rng(seed)
    q = np.zeros(shape, np.float32)
    for _ in range(count):
        c = [int(rng.integers(0, n)) for n in shape[:2]]
        c.append(int(rng.integers(low + 4, high - 4)))
        box = tuple(slice(max(0, k - 4), k + 4) for k in c)
        q[box] = rng.uniform(0.05, 2.0, q[box].shape)
    q[0, 0, low] = q[-1, -1, high] = 0.5
    return q


def noise(shape, seed):
    return np.random.default_rng(seed).uniform(
        0.05, 2.0, shape).astype(np.float32)


def level(lwc, dx, z, origin=0.0):
    metres = {"units": "m"}
    nx, ny, _ = lwc.shape
    return xr.Dataset(
        {"QC": (("z", "y", "x"), lwc.transpose(2, 1, 0), {"units": "g/kg"})},
        coords={"x": ("x", origin + dx * np.arange(nx), metres),
                "y": ("y", origin + dx * np.arange(ny), metres),
                "z": ("z", z, metres)})


def extinction(lwc, z):
    return (float(optical_depth.liquid_mass_extinction(10.0))
            * lwc.astype(np.float64)) * optical_depth.air_density(z)


def b64(raw) -> str:
    return base64.b64encode(raw).decode()


def texels(got, kind):
    return np.frombuffer(base64.b64decode(got["data"]),
                         kind).reshape(got["shape"])


def demo_files(sigma, bricked, **changed):
    """A demo's directory, as little of one as the loader reads: `changed`
    goes over meta.json's bricks block."""
    nx, ny, nz = sigma.shape
    files = {"map.bin": b64(np.zeros((ny, nx), np.float32).tobytes())}
    volume = {"shape_xyz": [nx, ny, nz], "bmin": [0.0, 0.0, 0.0],
              "bmax": [100.0 * nx, 100.0 * ny, 50.0 * nz],
              "format": "r16float", "compression": "gzip"}

    def put(name, raw):
        files[name] = b64(gzip.compress(raw, mtime=0))
        return {"file": name, "bytes_uncompressed": len(raw)}

    if bricked:
        used = fieldbricks.occupancy(sigma)
        atlas, index = fieldbricks.pack(sigma, used)
        volume["bricks"] = {
            "voxels": fieldbricks.BRICK_VOXELS, "count": int(used.sum()),
            "used": float(used.mean()), "atlas_shape_xyz": list(atlas.shape),
            **put("bricks.bin.gz", atlas.tobytes()),
            "index": {"shape_xyz": list(index.shape), "format": "r32uint",
                      **put("brick-index.bin.gz", index.tobytes())},
            **changed}
    else:
        volume.update(put("volume.bin.gz", sigma.tobytes()))
    files["meta.json"] = b64(json.dumps({
        "id": "test", "title": "test", "periodic": True, "volume": volume,
        "map": {"file": "map.bin", "shape_yx": [ny, nx]}}).encode())
    return files


@pytest.fixture(scope="module")
def loaded(tmp_path_factory):
    if shutil.which("node") is None:
        pytest.skip("needs node")
    if not _cdp_reachable():
        pytest.skip(f"no Chrome DevTools endpoint on port {CDP_PORT} "
                    "(see tools/tint_check.mjs for the Chrome command)")
    work = tmp_path_factory.mktemp("fields")
    z = 300.0 + 100.0 * np.arange(SHAPE[2])
    lwc = {"sparse": lumps(SHAPE, 1, 6, *BAND), "full": noise(SHAPE, 2),
           "outer": lumps(SHAPE, 3, 6, *BAND)}
    files = []
    for name in ("sparse", "full"):
        level(lwc[name], 100.0, z).to_netcdf(work / f"{name}.nc")
    # A nest of 40 m voxels inside the outer level, mostly clear itself.
    inner_z = 1500.0 + 40.0 * np.arange(40)
    lwc["inner"] = lumps((48, 48, 40), 4, 3, 0, 39)
    level(lwc["outer"], 100.0, z).to_netcdf(work / "nested.nc", group="outer")
    level(lwc["inner"], 40.0, inner_z, origin=1000.0).to_netcdf(
        work / "nested.nc", group="inner", mode="a")
    for name in ("sparse", "full", "nested"):
        files.append({"name": f"{name}.nc",
                      "data": b64((work / f"{name}.nc").read_bytes())})
    sigma = lumps(SHAPE, 5, 6, 0, SHAPE[2] - 1).astype(np.float16)
    used = int(fieldbricks.occupancy(sigma).sum())
    demos = [demo_files(sigma, True), demo_files(sigma, False),
             demo_files(sigma, True, voxels=8),
             demo_files(sigma, True, atlas_shape_xyz=[18, 34, 34]),
             demo_files(sigma, True, count=used + 1),
             demo_files(sigma, True, atlas_shape_xyz=[17, 17, 17])]
    (work / "in.json").write_text(json.dumps(
        {"files": files, "demos": demos}))
    proc = subprocess.run(
        ["node", str(REPO / "tools" / "field_loaders_parity.mjs"),
         "--web", str(REPO / "web"), "--cdp", CDP_PORT,
         "--input", str(work / "in.json"), "--output", str(work / "out.json")],
        capture_output=True, text=True, timeout=300)
    if proc.returncode == 2:
        pytest.skip("the browser could not run: "
                    + (proc.stderr or proc.stdout).strip()[-400:])
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    got = json.loads((work / "out.json").read_text())
    return (lwc, z, inner_z), sigma, demos, got


def same_to_the_last_bit(have, want):
    """Equal as halves but for one step: the two hosts' mass extinctions
    differ in their last bits (float32 in Python)."""
    off = np.abs(have.view(np.int16).astype(int)
                 - want.astype(np.float16).view(np.int16).astype(int))
    assert off.max() <= 1 and np.mean(off > 0) < 0.05


@pytest.mark.parametrize("which, name", [(0, "sparse"), (2, "outer")])
def test_a_dropped_file_of_scattered_cloud_is_stored_as_its_bricks(
        loaded, which, name):
    (lwc, z, _), _, _, got = loaded
    field = got["files"][which]
    band = slice(BAND[0], BAND[1] + 1)
    want = extinction(lwc[name][..., band], z[band]).astype(np.float16)
    used = fieldbricks.occupancy(want)
    assert fieldbricks.store_as_bricks(used.mean())
    atlas, index = fieldbricks.pack(want, used)
    assert field["bricks"] is True
    assert field["shape"] == field["sceneShape"] == list(want.shape)
    assert field["row"] == [*want.shape, 1]
    np.testing.assert_array_equal(texels(field["index"], np.uint32), index)
    same_to_the_last_bit(texels(field["texture"], np.float16), atlas)


def test_a_dropped_file_full_of_cloud_is_stored_whole(loaded):
    (lwc, z, _), _, _, got = loaded
    field = got["files"][1]
    assert field["bricks"] is False and field["index"] is None
    assert field["row"] == [*SHAPE, 0]
    same_to_the_last_bit(texels(field["texture"], np.float16),
                         extinction(lwc["full"], z))


def test_a_nest_is_stored_whole(loaded):
    """However clear it is: the shader reads only the outer level as
    bricks."""
    (lwc, _, inner_z), _, _, got = loaded
    nest = got["files"][2]["nest"]
    want = extinction(lwc["inner"], inner_z)
    assert fieldbricks.store_as_bricks(
        fieldbricks.occupancy(want.astype(np.float16)).mean())
    assert nest["shape"] == list(want.shape)
    same_to_the_last_bit(texels(nest["texture"], np.float16), want)


def test_a_demo_is_stored_as_its_files_say(loaded):
    _, sigma, demos, got = loaded
    bricked, whole = got["demos"][:2]
    atlas, index = fieldbricks.pack(sigma, fieldbricks.occupancy(sigma))
    assert bricked["row"] == [*SHAPE, 1] and whole["row"] == [*SHAPE, 0]
    assert texels(bricked["texture"], np.uint16).tobytes() == atlas.tobytes()
    np.testing.assert_array_equal(texels(bricked["index"], np.uint32), index)
    assert texels(whole["texture"], np.uint16).tobytes() == sigma.tobytes()
    # The trailer a lighting is matched against is the streamed file's.
    for field, name, raw in ((bricked, "bricks.bin.gz", atlas),
                             (whole, "volume.bin.gz", sigma)):
        packed = base64.b64decode(demos[got["demos"].index(field)][name])
        assert field["trailer"]["bytes"] == len(packed)
        assert field["trailer"]["crc32"] == zlib.crc32(raw.tobytes())


def test_bricks_the_shader_could_not_read_are_refused_with_words(loaded):
    _, _, _, got = loaded
    refused = [demo.get("refused") for demo in got["demos"][2:]]
    for said, words in zip(refused, ("8 voxels a side", "not a whole number",
                                     "meta.json says",
                                     "outside an atlas"), strict=True):
        assert said and words in said and "prebake_demos.py" in said, refused
