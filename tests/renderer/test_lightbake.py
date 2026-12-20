"""witness's light bake (cloudyview/soar/lightbake.py and
shader/lightbake.wgsl).

Checks with exact answers: the majorant grid against pathtracer.py's numpy,
the sun's unscattered beam in a tiled slab, a uniform sky in an empty box.
Then what the tally promises: the same integers whatever the number of
lanes, a counter that wraps is an error, and a bake knows what it is for.
The GPU ones skip without a real adapter.
"""

import math

import numpy as np
import pytest

from cloudyview import scattering
from cloudyview.soar import lightbake as lbk
from cloudyview.soar.pathtracer import brick_majorant, empty_reach
from tests.conftest import soar_gpu_adapter

gpu = pytest.mark.skipif(soar_gpu_adapter() is None,
                         reason="needs a real GPU adapter")
VOXEL = 25.0


@pytest.fixture(scope="module")
def device():
    if soar_gpu_adapter() is None:
        pytest.skip("needs a real GPU adapter")
    import wgpu
    return wgpu.gpu.request_adapter_sync(
        power_preference="high-performance").request_device_sync()


def baker(device, sigma, periodic, ice_fraction=None):
    field = lbk.FieldOnDevice(
        sigma, bmin=(0.0, 0.0, 0.0),
        bmax=tuple(n * VOXEL for n in sigma.shape), periodic=periodic,
        ice_fraction=ice_fraction, device=device)
    return field, lbk.LightBaker(field)


def blobs(shape, seed, count=3):
    """A few cubes of cloud in a field that is otherwise empty."""
    rng = np.random.default_rng(seed)
    sigma = np.zeros(shape, np.float32)
    for _ in range(count):
        c = [rng.integers(0, n) for n in shape]
        cube = tuple(slice(max(0, a - 3), a + 4) for a in c)
        sigma[cube] = rng.random(sigma[cube].shape) * 0.01
    return sigma


@gpu
@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("shape", [(40, 36, 22), (160, 128, 61)])
def test_the_majorant_grid_is_pathtracers(device, periodic, shape):
    """The bake's grid (bricks.wgsl's, its cells the bricks) is, bit for
    bit, what PathTracer.upload_volume makes from brick_majorant and
    empty_reach."""
    sigma = blobs(shape, seed=sum(shape) + periodic)
    _, b = baker(device, sigma, periodic)
    half = sigma.astype(np.float16)
    want = brick_majorant(half, lbk.CELL_VOXELS, periodic).astype(np.float32)
    empty = want == 0
    want = np.nextafter(want * np.float32(1.0 + 1e-5), np.float32(np.inf))
    reach = empty_reach(~empty, periodic=periodic).astype(np.float32)
    want[empty] = -reach[empty]
    got = b.majorants()
    np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))
    assert got.min() < -1                   # some reach beyond one cell


@gpu
@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("stored", ["whole", "bricks"])
def test_the_majorant_grid_is_the_same_in_one_submit_or_many(
        device, periodic, stored, monkeypatch):
    """bricks.wgsl's grid built with each pass in one submit, and with each
    pass cut into submits of one workgroup of 64 bricks, is the same to the
    bit, and is the pathtracer's: a submit is kept short because a driver
    resets the device under a job of 2 s (bricks.SUBMIT_READS)."""
    from cloudyview.soar import bricks, fieldbricks
    monkeypatch.setattr(fieldbricks, "store_as_bricks",
                        lambda used: stored == "bricks")
    shape = (160, 128, 61)
    sigma = blobs(shape, seed=11 + periodic)
    field = lbk.FieldOnDevice(
        sigma, bmin=(0.0, 0.0, 0.0),
        bmax=tuple(n * VOXEL for n in shape), periodic=periodic,
        ice_fraction=None, device=device)
    assert bool(field.store.bricks) == (stored == "bricks")
    c = lbk.CELL_VOXELS
    count = int(np.prod(bricks.brick_dims(shape, c)))
    builder = bricks.BrickBuilder(device, periodic=periodic)
    grids = []
    for reads in (bricks.SUBMIT_READS, 1):
        per = bricks.submit_bricks((c + 2) ** 3, reads)
        assert (per >= count) == (reads != 1) and per % bricks.WORKGROUP == 0
        buf = builder.build(field.store, c, submit_reads=reads)
        grids.append(np.frombuffer(
            lbk.read_waiting(device.queue, buf), np.uint32)[:count].copy())
        buf.destroy()
    np.testing.assert_array_equal(grids[0], grids[1])
    half = sigma.astype(np.float16)
    want = brick_majorant(half, c, periodic).astype(np.float32)
    empty = want == 0
    want = np.nextafter(want * np.float32(1.0 + 1e-5), np.float32(np.inf))
    want[empty] = -empty_reach(~empty, periodic=periodic).astype(
        np.float32)[empty]
    np.testing.assert_array_equal(grids[0], want.reshape(-1).view(np.uint32))


def test_a_submit_of_the_grid_is_whole_workgroups_within_a_dispatch():
    """bricks.submit_bricks: whole workgroups, one at least, a dispatch's
    most at most; a brick of 4 voxels reads 216 values in br_brick_max."""
    from cloudyview.soar import bricks
    assert bricks.submit_bricks(1) == bricks.ROW
    assert bricks.submit_bricks(216) == bricks.ROW
    assert bricks.submit_bricks(18 ** 3) == 92032
    assert bricks.submit_bricks(18 ** 3) % bricks.WORKGROUP == 0
    assert bricks.submit_bricks(10 ** 12) == bricks.WORKGROUP
    assert bricks.submit_bricks(216, 64 * 216 * 3) == 3 * bricks.WORKGROUP


@gpu
def test_the_beam_in_a_tiled_slab(device):
    """band0_only tallies the unscattered beam: in a tiled slab of uniform
    extinction it is exp(-tau / sin(elevation)), tau the vertical depth to
    the top, the field's taper in its top and bottom half voxels
    included."""
    shape, sigma0, elevation = (32, 32, 40), 2e-3, 60.0
    _, b = baker(device, np.full(shape, sigma0, np.float32), True)
    light = b.bake(sun_azimuth=30.0, sun_elevation=elevation,
                   sun_irradiance=(1.0, 1.0, 1.0),
                   liquid=scattering.liquid(), photons=1 << 22, rounds=8,
                   band0_only=True, lanes=1 << 16)
    nz, fine = shape[2], 64
    z = (np.arange(nz * fine) + 0.5) / fine         # in voxels
    sigma = sigma0 * np.clip(np.minimum(z + 0.5, nz + 0.5 - z), 0.0, 1.0)
    dz = VOXEL / fine
    tau = np.cumsum((sigma * dz)[::-1])[::-1] - 0.5 * sigma * dz
    want = np.exp(-tau / math.sin(math.radians(elevation)))
    want = want.reshape(-1, lbk.CELL_VOXELS * fine).mean(axis=1)
    got = light.sun[..., 1]
    assert light.stats["sun"]["violations"] == 0
    # Each layer's mean within 0.3 %, each cell within its own noise.
    np.testing.assert_allclose(got.mean(axis=(0, 1)), want, rtol=3e-3)
    z_scores = (got - want) / light.sun_se
    assert np.abs(z_scores).max() < 5.0
    # Grey light stays grey, to the rounding of each channel's integers.
    np.testing.assert_allclose(light.sun[..., 0], light.sun[..., 2], rtol=1e-4)


@gpu
@pytest.mark.parametrize("periodic", [False, True])
def test_a_uniform_sky_gives_2pi_everywhere(device, periodic):
    """Radiance 1 from every direction above the horizon and an empty box:
    the scalar flux is 2 pi at every point, whether the light comes in by
    the top and the sides (open) or the top alone (tiled). The field is a
    trace of cloud, so that no cell is skipped."""
    _, b = baker(device, np.full((24, 20, 12), 1e-7, np.float32), periodic)
    light = b.bake(sun_azimuth=0.0, sun_elevation=45.0,
                   sun_irradiance=(1.0, 1.0, 1.0),
                   liquid=scattering.liquid(), sky=np.ones((32, 64, 3)),
                   photons=1 << 16, sky_photons=1 << 22, rounds=8,
                   lanes=1 << 16)
    ratio = light.sky / (2.0 * math.pi)
    assert abs(ratio.mean() - 1.0) < 3e-3
    assert np.abs(ratio - 1.0).max() < 0.02


@gpu
def test_the_sky_is_even_across_a_tiled_box_37_cells_wide(device):
    """The uniform sky again in a tiled box 37 cells along x and 13 along y:
    widths at which a float's quotient put a photon that crossed the period's
    wall in the right cell at the wrong place, or in no cell
    (tests/renderer/test_integer_wrap.py says on which cards). Then the cells
    by the wall were out by tens of per cent."""
    _, b = baker(device, np.full((148, 52, 12), 1e-7, np.float32), True)
    assert b.cell_dims[:2] == (37, 13)
    light = b.bake(sun_azimuth=0.0, sun_elevation=45.0,
                   sun_irradiance=(1.0, 1.0, 1.0),
                   liquid=scattering.liquid(), sky=np.ones((32, 64, 3)),
                   photons=1 << 16, sky_photons=1 << 22, rounds=8,
                   lanes=1 << 16)
    ratio = light.sky / (2.0 * math.pi)
    assert abs(ratio.mean() - 1.0) < 3e-3
    # By column of cells along each axis, where the wall's error stood out.
    assert np.abs(ratio.mean(axis=(1, 2, 3)) - 1.0).max() < 0.01
    assert np.abs(ratio.mean(axis=(0, 2, 3)) - 1.0).max() < 0.01
    assert np.abs(ratio - 1.0).max() < 0.06


@pytest.fixture(scope="module")
def cloud():
    """A block of cloud, liquid below and mostly ice above, in an open box."""
    rng = np.random.default_rng(3)
    shape = (64, 48, 40)
    sigma = np.zeros(shape, np.float32)
    sigma[16:48, 12:36, 10:30] = 0.02 * rng.random((32, 24, 20))
    ice = np.zeros(shape, np.float32)
    ice[:, :, 20:] = 0.7
    return sigma, ice


def bake_cloud(device, cloud, lanes, **kw):
    sigma, ice = cloud
    field, b = baker(device, sigma, False, ice_fraction=ice)
    light = b.bake(sun_azimuth=100.0, sun_elevation=40.0,
                   sun_irradiance=(1588.0, 1859.0, 1891.0),
                   liquid=scattering.liquid(), ice=scattering.ice(),
                   sky=np.full((16, 32, 3), 30.0), photons=1 << 21,
                   rounds=4, lanes=lanes, **kw)
    return field, light


@gpu
def test_the_tally_does_not_depend_on_the_lanes(device, cloud):
    """Integer tallies: the same photons on 4096 lanes and on 32768 give
    the same flux, bit for bit."""
    _, few = bake_cloud(device, cloud, 1 << 12)
    _, many = bake_cloud(device, cloud, 1 << 15)
    np.testing.assert_array_equal(few.sun, many.sun)
    np.testing.assert_array_equal(few.sky, many.sky)
    np.testing.assert_array_equal(few.sun_se, many.sun_se)
    for source in ("sun", "sky"):
        assert few.stats[source]["violations"] == 0
        assert few.stats[source]["cut"] == 0


@gpu
def test_a_round_not_wholly_folded_voids_the_bake(device, cloud, monkeypatch):
    """lb_fold counts the cells it folds and the host holds each round's
    count against the cells: a job the driver ends part-way is reported
    done, and its cells' tallies would be left for the next round or lost.
    With half the fold's rows left out, the bake raises in its first
    round."""
    def half_the_fold(self, enc, name, group, scene_group):
        cp = enc.begin_compute_pass()
        cp.set_pipeline(self.pipelines[name])
        cp.set_bind_group(0, scene_group)
        cp.set_bind_group(1, self.field.empty_group)
        cp.set_bind_group(2, group)
        rows = math.ceil(self.cells / lbk.ROW)
        cp.dispatch_workgroups(
            math.ceil(min(self.cells, lbk.ROW) / lbk.WORKGROUP),
            rows // 2 if name == "lb_fold" else rows, 1)
        cp.end()

    monkeypatch.setattr(lbk.LightBaker, "_per_cell", half_the_fold)
    with pytest.raises(RuntimeError, match="cells were folded in round 0"):
        bake_cloud(device, cloud, 1 << 15)


@gpu
def test_a_counter_that_wraps_voids_the_bake(device, cloud, monkeypatch):
    monkeypatch.setattr(lbk, "UNIT_TARGET", 2.0 ** 40)
    with pytest.raises(RuntimeError, match="wrapped"):
        bake_cloud(device, cloud, 1 << 15)


def test_a_bake_names_its_ice():
    assert lbk.ice_name(None) is None
    assert lbk.ice_name(scattering.ice("plate", "smooth")) == ("plate",
                                                               "smooth")
    p = scattering.ice()
    darker = scattering.PhaseFunction(p.angles_deg, p.values,
                                      np.minimum(p.coalbedo + 0.1, 1.0))
    assert lbk.ice_name(darker) == "custom"


@gpu
def test_a_bake_knows_its_field_and_sun(device, cloud, tmp_path):
    field, light = bake_cloud(device, cloud, 1 << 15)
    path = tmp_path / "cloud.light.npz"
    light.save(path)
    back = lbk.BakedLight.load(path)
    np.testing.assert_array_equal(back.sun, light.sun)
    np.testing.assert_array_equal(back.sky_se, light.sky_se)
    np.testing.assert_array_equal(back.complete, light.complete)
    assert back.photons == light.photons and back.shape == light.shape
    assert light.ice == (scattering.DEFAULT_HABIT,
                         scattering.DEFAULT_ROUGHNESS)
    assert back.ice == light.ice
    back.require(field.fingerprint, 100.0, 40.0)
    with pytest.raises(ValueError, match="sun"):
        back.require(field.fingerprint, 101.0, 40.0)
    other = cloud[0].copy()
    other[30, 20, 15] *= 2.0
    moved = lbk.FieldOnDevice(other, bmin=field.bmin, bmax=field.bmax,
                              periodic=False, ice_fraction=cloud[1],
                              device=device)
    with pytest.raises(ValueError, match="another field"):
        back.require(moved.fingerprint, 100.0, 40.0)
