"""The field stored as its bricks that hold cloud reads as the field stored
whole (shader/volume.wgsl sample_field_bricks, shader/bricks.wgsl br_voxel):
the majorant grid exactly, the pictures to within the rounding of the
card's filter weights. Tiled and not, with sizes that are not whole bricks.
"""
import numpy as np
import pytest

from cloudyview import scattering
from cloudyview.soar import fieldbricks as fb
from cloudyview.soar import lightbake as lbk
from cloudyview.soar import lightmarch as lmh
from cloudyview.soar.uniforms import SceneState, ViewState
from tests.conftest import soar_gpu_adapter

gpu = pytest.mark.skipif(soar_gpu_adapter() is None,
                         reason="needs a real GPU adapter")
SUN = (1.5, 1.3, 1.0)
VOXEL = (50.0, 50.0, 25.0)
BMIN = (0.0, 0.0, 500.0)


@pytest.fixture(scope="module")
def device():
    if soar_gpu_adapter() is None:
        pytest.skip("needs a real GPU adapter")
    import wgpu
    return wgpu.gpu.request_adapter_sync(
        power_preference="high-performance").request_device_sync()


def clouds(shape, seed=1):
    """A few lumps of cloud in clear air, with cloud at the field's corners
    so that the wrap and the edges are read."""
    rng = np.random.default_rng(seed)
    s = np.zeros(shape, np.float32)
    for _ in range(6):
        c = [int(rng.integers(0, n)) for n in shape]
        box = tuple(slice(max(0, k - 5), k + 5) for k in c)
        s[box] = 0.004 + 0.02 * rng.random(s[box].shape)
    s[:3, :3, :3] = 0.01
    s[-3:, -3:, -3:] = 0.015
    return s


def bmax(shape):
    return tuple(np.asarray(BMIN) + np.asarray(shape) * np.asarray(VOXEL))


def views(shape, sun_az, sun_el, size=(96, 64)):
    top = bmax(shape)
    mid = [0.5 * (a + b) for a, b in zip(BMIN, top)]
    def v(pos, az, el):
        return ViewState(camera_position=list(pos), azimuth=az, elevation=el,
                         fov=70.0, output_size=size, render_size=size,
                         sun_azimuth=sun_az, sun_elevation=sun_el)
    return [v((mid[0], mid[1], 100.0), 30.0, 35.0),          # from below
            v(mid, 200.0, 0.0),                               # inside, level
            v((-800.0, -600.0, top[2] + 400.0), 40.0, -25.0),  # from outside
            v((top[0] - 10.0, top[1] - 10.0, top[2] - 20.0), 45.0, 10.0)]


def close(a, b, what, strays=0):
    """`a` and `b` the same picture, but for `strays` pixels."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    scale = max(a.mean(), 1e-9)
    off = (np.abs(a - b).max(axis=-1) / scale > 0.03).sum()
    assert abs(b.mean() / scale - 1.0) < 1e-4, what
    assert off <= strays, (what, off)
    assert np.quantile(np.abs(a - b), 0.99) / scale < 3e-3, what


@gpu
@pytest.mark.parametrize("shape, periodic", [
    ((64, 48, 32), True), ((64, 48, 32), False),
    # Sides that are whole cells of the bake (4 voxels) and not whole bricks.
    ((52, 72, 23), True), ((50, 70, 23), False)])
def test_witness_through_bricks_is_witness(device, shape, periodic):
    sigma = clouds(shape)
    sun_az, sun_el = 60.0, 40.0
    liquid = scattering.liquid()
    made = {}
    for bricks in (False, True):
        field = lbk.FieldOnDevice(sigma, bmin=BMIN, bmax=bmax(shape),
                                  periodic=periodic, ice_fraction=None,
                                  device=device, bricks=bricks)
        assert field.store.bricks is bricks
        baker = lbk.LightBaker(field)
        majorant = np.frombuffer(device.queue.read_buffer(baker.majorant_buf),
                                 np.float32).copy()
        if not bricks:
            light = baker.bake(sun_azimuth=sun_az, sun_elevation=sun_el,
                               sun_irradiance=SUN, liquid=liquid,
                               photons=1 << 17, rounds=2)
            fingerprint = field.fingerprint
        assert field.fingerprint == fingerprint
        m = lmh.LightMarcher(baker, light, liquid=liquid)
        # The mean of 16 frames: rounding decides now and then whether a step's
        # light is read or a neighbour's counts for it (LM_LIT), so one frame's
        # pixels differ by more than the two stores do.
        made[bricks] = (majorant, [
            np.mean([m.render(v, seed=s).radiance.astype(np.float64)
                     for s in range(16)], axis=0)
            for v in views(shape, sun_az, sun_el)])
    # One voxel at a time the bricks hold the field exactly.
    assert np.array_equal(made[False][0], made[True][0])
    for k, (a, b) in enumerate(zip(made[False][1], made[True][1])):
        assert a.max() > 0
        # Where the field's sides are not whole bricks a ray in some thousands
        # takes another step at its edge: over 8 such means, 0 to 3 of a view's
        # 6144 pixels are off by more than 3 % of the mean.
        close(a, b, f"view {k}",
              strays=0 if all(n % 8 == 0 for n in shape) else 3)


@gpu
@pytest.mark.parametrize("periodic", [True, False])
def test_glimpse_through_bricks_is_glimpse(device, periodic):
    from cloudyview.soar.renderer import SoarRenderer
    shape = (64, 48, 32)
    sigma = clouds(shape)
    state = SceneState(bmin=list(BMIN), bmax=list(bmax(shape)), dt_view=12.5,
                       dt_light=25.0, periodic=periodic)
    r = SoarRenderer(periodic=periodic, tone_map=False, device=device)
    pictures = {}
    for bricks in (False, True):
        r.upload_volume(sigma, bricks=bricks)
        pictures[bricks] = [r.render(state, v, frames=4)
                            for v in views(shape, 60.0, 40.0)]
    for k, (a, b) in enumerate(zip(pictures[False], pictures[True])):
        close(a[..., :3], b[..., :3], f"view {k}")
    # The modules of both forms are kept: back to a field stored whole, the
    # same renderer draws its own pictures again, to the bit.
    r.upload_volume(sigma, bricks=False)
    for v, a in zip(views(shape, 60.0, 40.0), pictures[False]):
        assert np.array_equal(r.render(state, v, frames=4), a)


@gpu
def test_a_renderer_with_no_field_says_so(device):
    """The form of the field is a switch of every module, so there is none
    to draw with before a field is uploaded."""
    from cloudyview.soar.renderer import SoarRenderer
    shape = (64, 48, 32)
    state = SceneState(bmin=list(BMIN), bmax=list(bmax(shape)), dt_view=12.5,
                       dt_light=25.0, periodic=True)
    r = SoarRenderer(periodic=True, device=device)
    with pytest.raises(RuntimeError, match="upload_volume"):
        r.render(state, views(shape, 60.0, 40.0)[0], frames=1)


@gpu
def test_the_rule_picks_the_form(device):
    """A field of scattered lumps goes to bricks; one that is cloud nearly
    everywhere stays whole."""
    lumps = np.zeros((64, 64, 32), np.float32)
    lumps[10:20, 10:20, 5:15] = 0.01
    deck = np.full((64, 64, 32), 0.01, np.float32)
    deck[:, :, :2] = 0.0
    assert fb.FieldStore(device, lumps).bricks
    assert not fb.FieldStore(device, deck).bricks
