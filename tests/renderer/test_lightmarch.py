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
def test_a_long_step_counts_a_thin_far_cloud_at_its_depth(device):
    """A sheet of cloud 40 m thick, 3 km from the camera past empty cells,
    without air. With lod_degrees 1.8 a step there is some 100 m, so a ray
    meets the sheet with one sample or with none; over the rays and the
    seeds the optical depth they count is the sheet's all the same (the
    steps fall where they would without the hops over the empty cells:
    lm_hop_end). A hop of whole steps of its first step's length counted
    2 to 3 % too much here."""
    sigma = np.zeros((400, 32, 32), np.float32)
    sigma[300:304] = 0.01
    m, _ = marcher(device, sigma, (10.0, 40.0, 40.0), False, 30.0, 60.0)
    size = (128, 128)
    v = view((-200.0, 640.0, 640.0), 90.0, 0.0, 4.0, size, 30.0, 60.0)
    ys, xs = np.mgrid[0:size[1], 0:size[0]] + 0.5
    d = ray_directions(v, np.stack([xs, ys], axis=-1))
    assert d[..., 0].min() > 0.99
    exact = 0.01 * 40.0 / d[..., 0]
    seeds = 16
    for lod, tolerance in ((0.0, 0.002), (1.8, 0.01)):
        depth = sum(m.render(v, seed=s, lod_degrees=lod).depth.astype(
            np.float64) for s in range(seeds)) / seeds
        assert abs(depth.mean() / exact.mean() - 1.0) < tolerance, lod


@gpu
def test_no_march_toward_the_sun_past_its_bound(device):
    """A thread marches toward the sun from every point of its view ray, so
    a march all the way over thousands of voxels runs for seconds and can
    lose the device: render refuses one past SUN_MARCH_MAX_VOXELS, and says
    what to do instead. A tiled field 3.2 km thick under a sun 2 degrees up
    is 3,668 voxels of 25 m from floor to top toward it; a box 800 m tall,
    not tiled, under a sun 40 degrees up, its height over the sine."""
    sigma = np.zeros((16, 16, 128), np.float32)
    sigma[:, :, 60:64] = 1e-4
    el = 2.0
    m, _ = marcher(device, sigma, (400.0, 400.0, 25.0), True, 277.0, el,
                   photons=1 << 12)
    want = 3200.0 / math.sin(math.radians(el)) / 25.0
    assert m.sun_path_voxels() == pytest.approx(want, rel=1e-6)
    v = view((3200.0, 3200.0, 100.0), 277.0, 10.0, 60.0, (16, 16), 277.0, el)
    for kw in ({"direct_tau": True},
               {"near_voxels": lmh.SUN_MARCH_MAX_VOXELS + 1.0}):
        with pytest.raises(ValueError,
                           match=r"SUN_MARCH_MAX_VOXELS.*near_voxels=128"):
            m.render(v, **kw)
    m.render(v)                             # near 16, then the grid
    small = np.zeros((16, 16, 8), np.float32)
    small[4:10, 4:10, 2:5] = 1e-3
    m, _ = marcher(device, small, 100.0, False, 30.0, 40.0, photons=1 << 12)
    assert m.sun_path_voxels() == pytest.approx(
        800.0 / math.sin(math.radians(40.0)) / 100.0, rel=1e-6)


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


@gpu
@pytest.mark.parametrize("wind, look_down", [(5.0, 20.0), (12.0, 3.0)])
def test_the_sea_is_the_tracers(device, wind, look_down):
    """With nothing else in the scene (an empty tiled field, no air, a sky of
    one radiance), the march's sea is the path tracer's: the sun's light off
    the facets and the water's body, and the sky that the one ray on from
    the sea finds, off a facet or out of the water. Steep and grazing, light
    and strong wind. Each pixel's mean agrees within the tracer's noise and
    the march's own (its rays per pixel draw the facets), and the sea's
    whole within a few of the tracer's standard errors of it."""
    from cloudyview.atmosphere import Air
    from cloudyview.soar.pathtracer import PathTracer
    from cloudyview.soar.uniforms import SceneState
    sky_radiance, sun_az, sun_el, size = 0.05, 40.0, 30.0, (64, 48)
    sigma = np.zeros((16, 16, 8), np.float32)
    voxel = (50.0, 50.0, 25.0)
    m, _ = marcher(device, sigma, voxel, True, sun_az, sun_el,
                   sky=np.full((16, 32, 3), sky_radiance),
                   bmin=(0.0, 0.0, 500.0))
    v = view((0.0, 0.0, 50.0), sun_az, -look_down, 40.0, size, sun_az,
             sun_el)
    mine = m.render(v, wind_speed=wind, sub=16,
                    sun_disc=False).radiance.astype(np.float64)
    pt = PathTracer(periodic=True, device=device)
    pt.upload_volume(sigma, ice_fraction=None)
    pt.set_phase(scattering.liquid(), None,
                 peak_share=scattering.PEAK_SHARE)
    bmax = [0.0 + 16 * 50.0, 16 * 50.0, 500.0 + 8 * 25.0]
    state = SceneState(bmin=[0.0, 0.0, 500.0], bmax=bmax, dt_view=12.5,
                       dt_light=12.5, periodic=True, ocean_enabled=True)
    r = pt.render(state, v, spp=512, air=Air.none(), sun_irradiance=SUN,
                  seed=5, wind_speed=wind,
                  escape_radiance=(sky_radiance,) * 3)
    lum = np.array([0.2126, 0.7152, 0.0722])
    w, h = size
    rows = (np.arange(h) + 0.5)[:, None] * np.ones((1, w))
    cols = np.ones((h, 1)) * (np.arange(w) + 0.5)[None, :]
    d = ray_directions(v, np.stack([cols, rows], axis=-1))
    sea = d[..., 2] < -0.01
    assert sea.sum() > 1000
    mine_l, theirs, se = mine @ lum, r.mean @ lum, r.luminance_se
    whole_se = np.sqrt(np.sum(se[sea] ** 2))
    assert abs(mine_l[sea].sum() - theirs[sea].sum()) < 4.0 * whole_se + \
        1e-3 * theirs[sea].sum()
    z = (mine_l - theirs) / np.maximum(se, 1e-12)
    assert abs(np.median(z[sea])) < 0.5
    assert np.mean(np.abs(z[sea]) > 5.0) < 0.03


@gpu
def test_the_glint_under_a_thin_cloud_is_the_tracers(device):
    """Under a uniform slab of cloud (optical depth 0.5, 1 toward a sun 30
    degrees up), looking at the sun's glint: the light the cloud's forward
    peak turned on its way in comes with the thinned beam, at the sea's
    sunlit term, and the ray on from the sea scatters the beam by the rest
    of the phase function without the peak, as the tracer's paths past a
    camera ray's first scattering do. Scattered by the whole function, the
    peak's light was counted twice and the glint was some 13 % bright. Only
    the pixels whose mirror ray is within 10 degrees of the sun are
    compared: further off, the sea shows the slab's underside, which the
    march has some 20 % dark (a black floor shows the same) for reasons of
    its own."""
    from cloudyview.atmosphere import Air
    from cloudyview.soar.pathtracer import PathTracer
    from cloudyview.soar.uniforms import SceneState
    sky, sun_az, sun_el, size, wind = 0.05, 40.0, 30.0, (64, 48), 5.0
    sigma = np.full((16, 16, 8), 0.5 / 200.0, np.float32)
    m, _ = marcher(device, sigma, (50.0, 50.0, 25.0), True, sun_az, sun_el,
                   sky=np.full((16, 32, 3), sky), bmin=(0.0, 0.0, 500.0),
                   photons=1 << 18)
    v = view((0.0, 0.0, 50.0), sun_az, -sun_el, 40.0, size, sun_az, sun_el)
    mine = m.render(v, wind_speed=wind, sub=16,
                    sun_disc=False).radiance.astype(np.float64)
    pt = PathTracer(periodic=True, device=device)
    pt.upload_volume(sigma, ice_fraction=None)
    pt.set_phase(scattering.liquid(), None,
                 peak_share=scattering.PEAK_SHARE)
    state = SceneState(bmin=[0.0, 0.0, 500.0], bmax=[800.0, 800.0, 700.0],
                       dt_view=12.5, dt_light=12.5, periodic=True,
                       ocean_enabled=True)
    r = pt.render(state, v, spp=1024, air=Air.none(), sun_irradiance=SUN,
                  seed=5, wind_speed=wind, escape_radiance=(sky,) * 3)
    lum = np.array([0.2126, 0.7152, 0.0722])
    w, h = size
    rows = (np.arange(h) + 0.5)[:, None] * np.ones((1, w))
    cols = np.ones((h, 1)) * (np.arange(w) + 0.5)[None, :]
    d = ray_directions(v, np.stack([cols, rows], axis=-1))
    el, az = math.radians(sun_el), math.radians(sun_az)
    sun = np.array([math.cos(el) * math.sin(az), math.cos(el) * math.cos(az),
                    math.sin(el)])
    mirror = d * np.array([1.0, 1.0, -1.0])
    glint = (d[..., 2] < -0.01) & (mirror @ sun > math.cos(math.radians(10)))
    assert glint.sum() > 500
    ratio = (mine @ lum)[glint].sum() / (r.mean @ lum)[glint].sum()
    assert abs(ratio - 1.0) < 0.05, ratio


@gpu
def test_without_the_sea_the_floor_stays_black(device):
    """A ray going down past the cloud finds nothing at the floor unless the
    render has the sea: without air and without a wind, a view down at an
    empty field is black, and with one it is not."""
    sigma = np.zeros((16, 16, 8), np.float32)
    m, _ = marcher(device, sigma, (50.0, 50.0, 25.0), True, 40.0, 30.0,
                   bmin=(0.0, 0.0, 500.0))
    v = view((0.0, 0.0, 50.0), 40.0, -30.0, 20.0, (16, 12), 40.0, 30.0)
    assert np.all(m.render(v).radiance == 0.0)
    assert np.all(m.render(v, wind_speed=5.0).radiance.sum(axis=-1) > 0.0)


@gpu
def test_a_picture_does_not_depend_on_its_tiles(device, monkeypatch):
    """render() sizes its dispatches to SUBMIT_BUDGET_S: whole rows while 8
    of them fit it, else columns of 8 rows (a dispatch too long to yield
    loses the device's context). With a budget too small for any of that,
    every dispatch is 8 x 8 pixels, the last of a row and of a column cut
    short by the picture's edge, and the picture is the same to the bit."""
    rng = np.random.default_rng(5)
    sigma = rng.uniform(0.0, 0.02, (16, 16, 8)).astype(np.float32)
    m, _ = marcher(device, sigma, (50.0, 50.0, 25.0), True, 30.0, 40.0)
    v = view((400.0, -300.0, 100.0), 20.0, 10.0, 50.0, (60, 44), 30.0, 40.0)
    whole = m.render(v, sub=2)
    monkeypatch.setattr(lmh, "SUBMIT_BUDGET_S", 1e-9)
    tiled = m.render(v, sub=2)
    assert np.any(whole.depth > 0.5)
    assert np.array_equal(whole.radiance, tiled.radiance)
    assert np.array_equal(whole.depth, tiled.depth)
