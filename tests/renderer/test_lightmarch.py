"""witness's march (cloudyview/soar/lightmarch.py and
shader/lightmarch.wgsl), on scenes with exact answers.

An empty box shows the sky table and nothing else; the sun's disc, summed
over the pixels it covers, gives back the sun's irradiance; the first
scattering in a thin tiled slab is the closed form of single scattering.
Then what a march refuses: a light baked for another sun or phase function,
and a phase function that does not integrate to 1. The GPU ones skip
without a real adapter.
"""

import math

import numpy as np
import pytest

from cloudyview import scattering
from cloudyview.soar import lightbake as lbk
from cloudyview.soar import lightmarch as lmh
from cloudyview.soar.uniforms import ViewState
from tests.conftest import soar_gpu_adapter

gpu = pytest.mark.skipif(soar_gpu_adapter() is None,
                         reason="needs a real GPU adapter")
SUN = (1.5, 1.3, 1.0)


@pytest.fixture(scope="module")
def device():
    if soar_gpu_adapter() is None:
        pytest.skip("needs a real GPU adapter")
    import wgpu
    return wgpu.gpu.request_adapter_sync(
        power_preference="high-performance").request_device_sync()


def marcher(device, sigma, voxel, periodic, sun_az, sun_el, sky=None,
            photons=1 << 16, bmin=(0.0, 0.0, 0.0)):
    shape = np.array(sigma.shape)
    field = lbk.FieldOnDevice(
        sigma, bmin=tuple(bmin),
        bmax=tuple(np.asarray(bmin) + shape * np.asarray(voxel)),
        periodic=periodic, ice_fraction=None, device=device)
    baker = lbk.LightBaker(field)
    liquid = scattering.liquid()
    light = baker.bake(sun_azimuth=sun_az, sun_elevation=sun_el,
                       sun_irradiance=SUN, liquid=liquid, sky=sky,
                       photons=photons, rounds=2)
    return lmh.LightMarcher(baker, light, liquid=liquid, sky=sky), light


def view(position, azimuth, elevation, fov, size, sun_az, sun_el):
    return ViewState(camera_position=list(position), azimuth=azimuth,
                     elevation=elevation, fov=fov, output_size=size,
                     render_size=size, sun_azimuth=sun_az,
                     sun_elevation=sun_el)


def ray_directions(v: ViewState, points):
    """The camera's ray through each image point (pixels, y down), as
    lm_camera_ray aims it; the basis from the march's own uniforms."""
    from cloudyview.soar.uniforms import camera_basis
    forward, right, up = (np.asarray(b, np.float64)
                          for b in camera_basis(v.azimuth, v.elevation))
    w, h = v.output_size
    t = math.tan(math.radians(v.fov) / 2)
    x = (2 * points[..., 0] / w - 1) * t
    y = (1 - 2 * points[..., 1] / h) * t / (w / h)
    d = forward + x[..., None] * right + y[..., None] * up
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


@gpu
def test_an_empty_box_shows_the_sky(device):
    """No cloud: each pixel is the sky table at its rays, black below the
    horizon. The table is linear in its rows, so the texture's filtering
    is exact and the pixel's mean is the table at its rays' mean."""
    rows, cols = 24, 16
    sky = np.zeros((rows, cols, 3))
    sky[...] = (0.02 + 0.004 * np.arange(rows))[:, None, None]
    sky *= np.array([0.6, 0.8, 1.0])
    m, _ = marcher(device, np.zeros((16, 16, 8), np.float32), 100.0, False,
                   30.0, 40.0, sky=sky)
    v = view((800.0, 800.0, 400.0), 200.0, 10.0, 60.0, (48, 36), 30.0, 40.0)
    got = m.render(v, sub=4, sun_disc=False).radiance
    # The pixel's mean over a fine grid of its points.
    fine = 16
    ys, xs = np.mgrid[0:36, 0:48]
    off = (np.arange(fine) + 0.5) / fine
    pts = np.stack(np.broadcast_arrays(
        xs[..., None, None] + off[None, None, None, :],
        ys[..., None, None] + off[None, None, :, None]), axis=-1)
    d = ray_directions(v, pts)
    row = np.arcsin(np.clip(d[..., 2], 0, 1)) / (0.5 * np.pi) * (rows - 1)
    want = np.where(d[..., 2:] > 0, (0.02 + 0.004 * row)[..., None]
                    * np.array([0.6, 0.8, 1.0]), 0.0).mean(axis=(2, 3))
    # Pixels wholly above the horizon, clear of it.
    above = d[..., 2].min(axis=(2, 3)) > 0.02
    below = d[..., 2].max(axis=(2, 3)) < 0.0
    assert above.sum() > 1000 and below.sum() > 100
    assert np.all(got[below] == 0.0)
    # 16 jittered rays a pixel, over a sky that changes by a tenth across
    # it, and a half-float table: a few thousandths at most, unbiased.
    rel = got[above] / want[above] - 1.0
    assert abs(rel.mean()) < 3e-4
    assert np.abs(rel).max() < 6e-3


@gpu
def test_the_suns_disc_carries_its_irradiance(device):
    """Looking at the sun through no cloud: the radiance summed over the
    pixels, each times its solid angle, is the sun's irradiance."""
    az, el = 30.0, 40.0
    m, _ = marcher(device, np.zeros((16, 16, 8), np.float32), 100.0, False,
                   az, el)
    size, fov = (240, 240), 0.9
    v = view((800.0, 800.0, 400.0), az, el, fov, size, az, el)
    got = m.render(v, sub=4).radiance.astype(np.float64)
    t = math.tan(math.radians(fov) / 2)
    ys, xs = np.mgrid[0:size[1], 0:size[0]] + 0.5
    d = ray_directions(v, np.stack([xs, ys], axis=-1))
    forward = ray_directions(v, np.array([size[0] / 2, size[1] / 2]))
    cos = d @ forward
    solid = (2 * t / size[0]) * (2 * t / size[1]) * cos ** 3
    total = (got * solid[..., None]).sum(axis=(0, 1))
    np.testing.assert_allclose(total, SUN, rtol=4e-3)


def single_scattering(p_value, mu, mu0, tau):
    """Radiance (in the sun's irradiance) seen from below a slab of optical
    depth tau, looking up at cosine mu from the vertical, of light it
    scattered once from a sun at cosine mu0, with phase value p (albedo
    included)."""
    a = 1.0 / mu0 - 1.0 / mu
    if abs(a) < 1e-9:
        return p_value * tau / mu * math.exp(-tau / mu)
    return p_value / mu * math.exp(-tau / mu0) * math.expm1(tau * a) / a


@gpu
@pytest.mark.parametrize("direct_tau", [True, False])
def test_single_scattering_in_a_thin_tiled_slab(device, direct_tau):
    """The first scattering alone (no even part), the exact beam seen
    through the exact transmittance, below a uniform tiled slab: the closed
    form, which depends on the slab's profile only through its depth, so
    the layer's linear edges do not matter. With direct_tau the optical
    depth toward the sun is marched per point, else read from lm_tau's
    grid. The midpoint rule is exact where the field is linear, between
    voxel centres, and nearly so across them; soar's light_march_tau, a
    left sum, put this slab 2.3e-3 low."""
    shape, voxel = (16, 16, 24), 50.0
    sigma = np.zeros(shape, np.float32)
    sigma[:, :, 6:18] = 2e-4                # tau 0.12 over 12 voxels
    tau = 2e-4 * 12 * voxel
    az, el = 0.0, 55.0
    m, light = marcher(device, sigma, voxel, True, az, el)
    v = view((400.0, 400.0, 100.0), 180.0, 60.0, 4.0, (32, 32), az, el)
    got = m.render(v, sub=4, even_gain=0.0, through="exact",
                   beam_thinned=False, direct_tau=direct_tau,
                   sun_disc=False).radiance.astype(np.float64)
    ys, xs = np.mgrid[0:32, 0:32] + 0.5
    d = ray_directions(v, np.stack([xs, ys], axis=-1))
    sun = np.asarray(lbk.sun_direction(az, el), np.float64)
    p = lmh.disc_averaged(scattering.liquid(), light.sun_half_angle_deg)
    albedo = 1.0 - np.asarray(p.coalbedo, np.float64)
    x = 1.0 - d @ sun
    want = np.zeros(d.shape)
    for c in range(3):
        pv = albedo[c] * np.interp(x, p.one_minus_mu, p.values[:, c])
        want[..., c] = SUN[c] * np.vectorize(single_scattering)(
            pv, d[..., 2], sun[2], tau)
    ratio = got / want
    # The mean, to the march's jitter; each pixel, to its 16 rays' noise.
    assert abs(ratio.mean() - 1.0) < 5e-4
    assert np.abs(ratio - 1.0).max() < 4e-3


@gpu
def test_a_march_refuses_what_its_light_was_not_baked_for(device):
    sigma = np.zeros((16, 16, 8), np.float32)
    sigma[4:10, 4:10, 2:5] = 1e-3
    m, light = marcher(device, sigma, 100.0, False, 30.0, 40.0)
    other = view((800.0, 800.0, 400.0), 0.0, 0.0, 60.0, (16, 16), 31.0, 40.0)
    with pytest.raises(ValueError, match="sun"):
        m.render(other)
    p = scattering.liquid()
    darker = scattering.PhaseFunction(p.angles_deg, p.values,
                                      np.full(3, 0.01))
    with pytest.raises(ValueError, match="phase functions"):
        lmh.LightMarcher(m.baker, light, liquid=darker)
    four_pi = scattering.PhaseFunction(p.angles_deg, 4 * np.pi * p.values,
                                       p.coalbedo)
    with pytest.raises(ValueError, match="integrates"):
        lmh.LightMarcher(m.baker, light, liquid=four_pi)
    with pytest.raises(ValueError, match="integrates"):
        m.baker.bake(sun_azimuth=30.0, sun_elevation=40.0,
                     sun_irradiance=SUN, liquid=four_pi, photons=1 << 12)


@gpu
def test_a_tiled_slab_seen_from_far_off(device):
    """A tiled slab, cloud 40 m up a layer of empty cells, without air.
    A camera 4 m below it looking up at less than a millionth of a degree:
    its rays meet the slab 1e8 m out or more, where a float32 t is coarser
    than twice a step, and the march stood still there until its cap
    (dycoms's horizon without air); now it stops and they see nothing. A
    camera 100 m below looking up at 2e-4 radians: its rays enter the slab
    500 km out and reach the cloud 700 km out, within PERIODIC_MAX_RANGE_M
    of where they enter (the path tracer's span), and see it."""
    sigma = np.zeros((32, 32, 8), np.float32)
    sigma[:, :, 4:] = 0.01
    m, _ = marcher(device, sigma, (50.0, 50.0, 10.0), True, 30.0, 30.0,
                   bmin=(-800.0, -800.0, 1000.0))
    far = m.render(view((0.0, 0.0, 996.0), 0.0, 1e-6, 1e-6, (8, 8),
                        30.0, 30.0), sub=2)
    t0 = 4.0 / np.sin(np.radians(1.5e-6))
    step = 0.5 * 10.0
    assert t0 > 2.0 ** 24 * step
    assert np.all(far.radiance == 0.0) and np.all(far.depth == 0.0)
    el = math.degrees(2e-4)
    past = m.render(view((0.0, 0.0, 900.0), 0.0, el, 1e-6, (8, 8),
                         30.0, 30.0), sub=2)
    enter, cloud = 100.0 / 2e-4, 140.0 / 2e-4
    assert lmh.PERIODIC_MAX_RANGE_M < enter
    assert cloud < enter + lmh.PERIODIC_MAX_RANGE_M
    assert np.all(past.depth > 0.5) and np.all(past.radiance > 0.0)
    near = m.render(view((0.0, 0.0, 996.0), 0.0, 30.0, 10.0, (8, 8),
                         30.0, 30.0), sub=2)
    assert np.all(near.depth > 0.5) and np.all(near.radiance > 0.0)


@gpu
def test_a_long_clear_path_toward_a_low_sun(device):
    """lm_tau_to over tens of km in a wide tiled field, as stratified is
    (102 km across, a sun 4.5 degrees up): voxels 1.6 km wide and 25 m
    tall, a thin layer in every other row of cells, so the rows between are
    empty cells next to cloud and a ray toward a sun 2 degrees up crosses
    the field's seam in them up to 90 km out. A texel between two layers
    sees each layer above it whole: its optical depth is their sigma times
    their depth over the sine of the elevation, exactly (the field is linear
    between voxel centres). With a fixed hair past each empty run (1e-4 of
    a step, 1.25 mm here), a point the wrap put a fraction of a millimetre
    inside the seam got a run shorter than half t's float spacing past 32
    km, t stopped, and the march spun to its cap: a GPU hang on stratified
    at 4.5 degrees. The cap is now counted and raises, so the old code
    fails here instead of hanging."""
    shape, voxel = (64, 64, 128), (1600.0, 1600.0, 25.0)
    sigma = np.zeros(shape, np.float32)
    layers = shape[2] // 8
    for m in range(layers):
        sigma[:, :, 8 * m + 1:8 * m + 3] = 1e-4     # voxels 8m+1 and 8m+2
    el = 2.0
    m, _ = marcher(device, sigma, voxel, True, 277.0, el,
                   bmin=(-50.0, -50.0, 0.0))
    tau = m.read_tau()
    assert tau.shape == (32, 32, 64)        # texels of two voxels a side
    one = 1e-4 * 2 * voxel[2] / math.sin(math.radians(el))
    # Texel j's centre is on voxel face 2j + 1; those on 8m + 5 and 8m + 7
    # are clear of the layers' ramps, between layer m and m + 1.
    face = 2 * np.arange(tau.shape[2]) + 1
    want = (layers - 1 - face // 8) * one
    clear = ((face % 8 == 5) | (face % 8 == 7)) & (want > 0)
    # The grid holds half floats.
    np.testing.assert_allclose(tau[:, :, clear],
                               np.broadcast_to(want[clear],
                                               tau[:, :, clear].shape),
                               rtol=2e-3)
