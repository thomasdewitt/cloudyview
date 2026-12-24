"""witness's march (cloudyview/soar/lightmarch.py and
shader/lightmarch/), on scenes with exact answers.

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

from cloudyview import atmosphere, levels, scattering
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
            photons=1 << 16, bmin=(0.0, 0.0, 0.0), z_levels=None,
            bricks=None, air=None, raining=False):
    """`z_levels`: the heights of uneven levels, whose box the levels set
    (voxel's z is then not used). `bricks`: the stored form, by the rule
    if None. `air`: the air the light is baked in and the march goes
    through (an atmosphere.Air; with it there is no sky). `raining`: all
    of the cloud is rain."""
    shape = np.array(sigma.shape)
    bmin = np.asarray(bmin, np.float64)
    bmax = bmin + shape * np.asarray(voxel)
    if z_levels is not None:
        bmin[2], bmax[2] = levels.box_z(np.asarray(z_levels, np.float64))
    field = lbk.FieldOnDevice(
        sigma, bmin=tuple(bmin), bmax=tuple(bmax),
        periodic=periodic, ice_fraction=None, device=device,
        rain_fraction=np.ones(sigma.shape, np.float32) if raining else None,
        z_levels=z_levels, bricks=bricks)
    baker = lbk.LightBaker(field)
    kinds = dict(liquid=scattering.liquid(),
                 rain=scattering.rain() if raining else None)
    light = baker.bake(sun_azimuth=sun_az, sun_elevation=sun_el,
                       sun_irradiance=SUN, **kinds, sky=sky, air=air,
                       photons=photons, rounds=2)
    return lmh.LightMarcher(baker, light, **kinds, sky=sky), light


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
@pytest.mark.parametrize("direct_tau, kind", [
    (True, "liquid"), (False, "liquid"), (True, "rain")])
def test_single_scattering_in_a_thin_tiled_slab(device, direct_tau, kind):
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
    m, light = marcher(device, sigma, voxel, True, az, el,
                       raining=kind == "rain")
    v = view((400.0, 400.0, 100.0), 180.0, 60.0, 4.0, (32, 32), az, el)
    got = m.render(v, sub=16, even_gain=0.0, through="exact",
                   beam_thinned=False, direct_tau=direct_tau,
                   sun_disc=False).radiance.astype(np.float64)
    ys, xs = np.mgrid[0:32, 0:32] + 0.5
    d = ray_directions(v, np.stack([xs, ys], axis=-1))
    sun = np.asarray(lbk.sun_direction(az, el), np.float64)
    p = lmh.disc_averaged(getattr(scattering, kind)(),
                          light.sun_half_angle_deg)
    albedo = 1.0 - np.asarray(p.coalbedo, np.float64)
    x = 1.0 - d @ sun
    want = np.zeros(d.shape)
    for c in range(3):
        pv = albedo[c] * np.interp(x, p.one_minus_mu, p.values[:, c])
        want[..., c] = SUN[c] * np.vectorize(single_scattering)(
            pv, d[..., 2], sun[2], tau)
    ratio = got / want
    # The mean, to the march's jitter; each pixel, to its 256 rays' noise.
    # (A step this thin has its light read one time in four, LM_LIT_LEAST.)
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


def with_long_reads(monkeypatch, reads):
    """The march's shader with LM_LONG_READS set to `reads`, for the
    marchers made from here on in this test."""
    from cloudyview.soar import shader
    line = "const LM_LONG_READS: f32 = "
    whole = shader.assemble

    def assembled(program):
        source = whole(program)
        if program != "lightmarch":
            return source
        at = source.index(line)
        end = source.index(";", at)
        return source[:at] + f"{line}{float(reads)}" + source[end:]
    monkeypatch.setattr(shader, "assemble", assembled)


@gpu
def test_a_long_step_reads_a_thin_cloud_at_several_points(device, monkeypatch):
    """The sheet of test_a_long_step_counts_a_thin_far_cloud_at_its_depth,
    40 m of cloud in a step of some 100 m with lod_degrees 1.8, at each
    number of reads a long step may take (LM_LONG_READS). The depth the
    rays count is the sheet's at each, within 1 %: a step is taken when any
    of its reads is in cloud, and no hop passes a read. At one ray a pixel a
    frame's depth is spread by 1.12 of the sheet's with one read (a ray met
    the sheet with its one point or missed it), 0.36 with two and 0.20 with
    four; the shader as it stands is held to under 0.5, which one read does
    not meet. And a pixel's rays put their steps evenly between them
    (draws.wgsl): with two reads four rays' spread is a tenth of one's, 0.04,
    where four independent ones had half of it."""
    sigma = np.zeros((400, 32, 32), np.float32)
    sigma[300:304] = 0.01
    size = (128, 128)
    v = view((-200.0, 640.0, 640.0), 90.0, 0.0, 4.0, size, 30.0, 60.0)
    ys, xs = np.mgrid[0:size[1], 0:size[0]] + 0.5
    exact = 0.01 * 40.0 / ray_directions(v, np.stack([xs, ys], axis=-1))[..., 0]
    seeds = 16

    def mean_and_spread(reads, sub=1):
        if reads is not None:
            with_long_reads(monkeypatch, reads)
        m, _ = marcher(device, sigma, (10.0, 40.0, 40.0), False, 30.0, 60.0)
        frames = [m.render(v, seed=s, lod_degrees=1.8,
                           sub=sub).depth.astype(np.float64)
                  for s in range(seeds)]
        return (np.mean(frames) / exact.mean(),
                np.mean([f.std() for f in frames]) / exact.mean())

    mean, spread = mean_and_spread(None)
    assert abs(mean - 1.0) < 0.01
    assert spread < 0.5
    assert mean_and_spread(None, sub=2)[1] < 0.2 * spread
    spreads = {}
    for reads in (1, 2, 4):
        mean, spreads[reads] = mean_and_spread(reads)
        assert abs(mean - 1.0) < 0.01, reads
    assert spreads[1] > 0.9
    assert spreads[2] < 0.5 * spreads[1]
    assert spreads[4] < 0.75 * spreads[2]


def thin_cloud(name):
    """A field with a little thin cloud far from a camera, by name: what
    marcher() and view() take. Two shapes of box: a long one, 4 km of 10 m
    voxels along x, looked along from its end; and a tiled one 2.56 km
    across with levels 10 m apart (or uneven, 6 to 14 m), looked through at
    15 degrees from inside it or from above."""
    long_box = "sheet" in name or "column, open" in name
    if long_box:
        sigma = np.zeros((400, 32, 32), np.float32)
        if "sheet" in name:
            sigma[300:304] = 0.01
        else:
            sigma[300:304, 14:18, :] = 0.01
        x = 205.0 if "inside" in name else -200.0
        return dict(sigma=sigma, voxel=(10.0, 40.0, 40.0), periodic=False,
                    z_levels=None, position=(x, 640.0, 640.0),
                    azimuth=90.0, elevation=0.0, fov=4.0)
    sigma = np.zeros((64, 64, 128), np.float32)
    if "layer" in name:
        sigma[:, :, 100:104] = 0.01
    else:
        sigma[30:32, 30:32, :] = 0.01
    z_levels = None
    top = 1280.0
    if "uneven" in name:
        dz = 6.0 + 8.0 * np.arange(128) / 127.0
        z_levels = np.cumsum(dz) - 0.5 * dz
        top = float(dz.sum())
    above = "above" in name
    return dict(sigma=sigma, voxel=(40.0, 40.0, 10.0), periodic=True,
                z_levels=z_levels,
                position=(1285.0, 1285.0, top + 900.0 if above else 105.0),
                azimuth=30.0, elevation=-15.0 if above else 15.0, fov=8.0)


@gpu
@pytest.mark.parametrize("name", [
    "a sheet, open, from outside",
    "a sheet, open, from inside",
    "a sheet, open, from outside, as bricks",
    "a column, open, from outside",
    "a column, open, from inside, as bricks",
    "a layer, tiled, from inside",
    "a layer, tiled, from above",
    "a layer, tiled, from above, as bricks",
    "a layer, tiled, uneven, from inside",
    "columns, tiled, from inside",
    "columns, tiled, uneven, from above, as bricks",
])
@pytest.mark.parametrize("lod", [0.3, 0.6, 1.2, 1.8])
def test_a_step_by_angle_counts_thin_cloud_as_a_short_step_does(
        device, name, lod, thin_marchers):
    """Where cloud is does not move with lod_degrees: thin cloud kilometres
    from the camera past empty cells, where a step by the angle is longer
    than the cloud is thick, has over the picture and 16 seeds the mean
    optical depth it has with lod_degrees 0, within the scatter of the
    seeds' own means (4 standard errors of the difference, and the test
    refuses a case whose standard error is over 0.4 %: it would prove
    nothing) and 1e-4 of itself (a step's length follows the light left, so
    where the steps fall depends a little on the draw: 3e-5 of the depth in
    these cases at 0.3 degrees). The cloud is a sheet, a column, a layer or a lattice of
    columns; the field open or tiled, on even or uneven levels, stored
    whole or as bricks; the camera inside the box or outside it. No air,
    and cloud too thin for a ray to be given up, so every ray counts all it
    crosses. A hop over empty cells that did not end where the unhopped
    march would have put its steps counted the first case a third too deep
    at 1.8 degrees."""
    m, v, at_0 = thin_marchers(name)
    seeds = len(at_0)
    means = np.array([m.render(v, seed=s, lod_degrees=lod).depth.mean(
        dtype=np.float64) for s in range(seeds)])
    se = math.sqrt((means.var(ddof=1) + at_0.var(ddof=1)) / seeds)
    assert at_0.mean() > 1e-3, "the view misses the cloud"
    assert se < 0.004 * at_0.mean(), "too noisy a case to hold anything"
    assert abs(means.mean() - at_0.mean()) < 4.0 * se + 1e-4 * at_0.mean(), (
        means.mean() / at_0.mean(), se / at_0.mean())


@pytest.fixture(scope="module")
def thin_marchers(device):
    """thin_cloud(name)'s marcher and view, and each of 16 seeds' mean
    optical depth over the picture with lod_degrees 0, made once a case."""
    made = {}

    def get(name):
        if name not in made:
            c = thin_cloud(name)
            m, _ = marcher(device, c["sigma"], c["voxel"], c["periodic"],
                           30.0, 60.0, photons=1 << 12,
                           z_levels=c["z_levels"],
                           bricks=True if "as bricks" in name else False)
            v = view(c["position"], c["azimuth"], c["elevation"], c["fov"],
                     (128, 128), 30.0, 60.0)
            at_0 = np.array([m.render(v, seed=s).depth.mean(dtype=np.float64)
                             for s in range(16)])
            made[name] = (m, v, at_0)
        return made[name]
    return get


def thick_cloud(name):
    """A field whose cloud ends every ray that enters it, by name: an open
    box 4 km long, its last kilometre cloud, looked along from outside; or
    a tiled one 2.56 km across under a deck 400 m thick, looked up through
    from 105 m at 15 degrees, or `far` at 1.6: there the deck is 20 to 100
    km off along the rays."""
    if "slab" in name:
        sigma = np.zeros((400, 32, 32), np.float32)
        sigma[300:] = 0.05
        return dict(sigma=sigma, voxel=(10.0, 40.0, 40.0), periodic=False,
                    position=(-200.0, 640.0, 640.0), azimuth=90.0,
                    elevation=0.0, fov=4.0)
    sigma = np.zeros((64, 64, 128), np.float32)
    sigma[:, :, 88:] = 0.05
    far = "far" in name
    return dict(sigma=sigma, voxel=(40.0, 40.0, 10.0), periodic=True,
                position=(1285.0, 1285.0, 105.0), azimuth=30.0,
                elevation=1.6 if far else 15.0, fov=2.0 if far else 8.0)


@gpu
@pytest.mark.parametrize("name, within", [
    ("a slab, open", 1e-4),
    ("a deck, tiled", 1e-4),
    ("a deck, tiled, in air", 1e-4),
    ("a deck, tiled, far, in air", 5e-3),
])
def test_a_closed_ray_has_crossed_the_same_cloud_at_every_angle(
        device, name, within):
    """The other half of where cloud is: rays that are given up. A ray
    closed in cloud (lm.close_at) reports the cloud it crossed up to where
    it fell under its share, so the picture's mean optical depth is the
    one with lod_degrees 0 at every angle: to 1e-4 where the rays reach the
    cloud whole (measured: the same to five places), and to 0.5 % where
    haze has spent them to within a few times their share on the way (or
    altogether, in the picture's lower rows), measured 0.01 to 0.18 %.
    Counted to the end of the step that closed the ray, as it was, the
    depth rose with the angle by 1 to 6 % in the first three and by 20,
    44, 102 and 160 % in the last: a step by the angle is long, and a ray
    the air has all but spent is closed by its first step in cloud."""
    c = thick_cloud(name)
    air = None
    if "in air" in name:
        air = atmosphere.Air(
            haze_dry=0.3 / atmosphere.HAZE_HEIGHT_M
            / float(atmosphere.haze_growth(0.6)), relative_humidity=0.6)
    m, _ = marcher(device, c["sigma"], c["voxel"], c["periodic"], 30.0, 60.0,
                   photons=1 << 12, air=air)
    v = view(c["position"], c["azimuth"], c["elevation"], c["fov"],
             (64, 64), 30.0, 60.0)

    def depth(**march):
        return np.mean([m.render(v, seed=s, **march).depth.mean(
            dtype=np.float64) for s in range(4)])
    at_0 = depth()
    assert at_0 > 5.0, "the rays are not ended by the cloud"
    for lod in (0.3, 0.6, 1.2, 1.8):
        assert abs(depth(lod_degrees=lod) / at_0 - 1.0) < within, lod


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


def depth_toward(sigma, bmin, bmax, periodic, z_levels, points, toward,
                 steps=1500):
    """The optical depth of `sigma` from `points` (n, 3) along the unit
    vector `toward`, by midpoints on the CPU: the field linear between voxel
    centres, wrapped in x and y where it tiles, nothing outside its box."""
    shape = np.array(sigma.shape)
    ext = bmax - bmin
    far = (bmax[2] - points[:, 2]) / toward[2]
    near = np.zeros(len(points))
    if not periodic:
        with np.errstate(divide="ignore"):
            a = (bmin - points) / toward
            b = (bmax - points) / toward
        near = np.maximum(np.minimum(a, b).max(axis=1), 0.0)
        far = np.minimum(far, np.maximum(a, b).min(axis=1))
    length = np.maximum(far - near, 0.0)
    total = np.zeros(len(points))
    for i in range(steps):
        p = points + (near + (i + 0.5) / steps * length)[:, None] * toward
        g = (p - bmin) / ext * shape - 0.5
        if z_levels is not None:
            g[:, 2] = np.interp(p[:, 2], z_levels, np.arange(shape[2]))
        low = np.floor(g).astype(int)
        part = g - low
        value = np.zeros(len(points))
        for corner in np.ndindex(2, 2, 2):
            at = low + corner
            for k in range(3):
                at[:, k] = (at[:, k] % shape[k] if periodic and k < 2
                            else np.clip(at[:, k], 0, shape[k] - 1))
            weight = np.prod(np.where(corner, part, 1.0 - part), axis=1)
            value += weight * sigma[at[:, 0], at[:, 1], at[:, 2]]
        total += value
    return total * length / steps


@gpu
@pytest.mark.parametrize("periodic", [True, False])
@pytest.mark.parametrize("uneven", [False, True])
@pytest.mark.parametrize("bricks, el", [(False, 40.0), (True, 40.0),
                                        (False, 11.0)])
def test_each_texel_of_a_line_holds_its_own_depth(device, periodic, uneven,
                                                  bricks, el):
    """Where the grid toward the sun is of lines (sun_lines), each of its
    texels holds the optical depth from its own place (sample_sun_lines') to
    the sun, as marched there on the CPU: in tiled and open fields, whose
    lines leave the box at a side, on uneven levels, from bricks, and under
    a sun so low that the grid has half the lines and twice the levels."""
    rng = np.random.default_rng(11)
    sigma = np.zeros((40, 32, 24), np.float32)
    sigma[6:19, 4:15, 3:12] = rng.uniform(0.0, 0.02, (13, 11, 9))
    sigma[24:39, 14:31, 9:20] = rng.uniform(0.0, 0.01, (15, 17, 11))
    z = None
    if uneven:
        z = 20.0 + np.cumsum(np.linspace(30.0, 70.0, 24))
    az = 65.0
    m, _ = marcher(device, sigma, (50.0, 50.0, 50.0), periodic, az, el,
                   bmin=(-300.0, 100.0, 0.0), z_levels=z, bricks=bricks,
                   photons=1 << 12)
    assert m.tau_lines is not None
    f = m.field
    bmin, bmax = (np.asarray(b, np.float64) for b in (f.bmin, f.bmax))
    tau = m.read_tau()
    past, levels = m.tau_lines.past, m.tau_lines.levels
    assert past == (0 if periodic else 3)
    wide, deep = (20, 12) if el == 40.0 else (10, 24)
    assert tau.shape == (wide + 2 * past, 16 + 2 * past, deep)
    assert levels == deep
    ring = np.array(tau.shape[:2])
    texel = (bmax - bmin)[:2] / (ring - 2 * past)
    level = (np.arange(deep) + 0.5) / deep
    height = (bmin[2] + level * (bmax[2] - bmin[2]) if z is None else
              np.interp(level * 24 - 0.5, np.arange(24), z))
    x, y, k = (v.ravel() for v in np.indices(tau.shape))
    # The place in texels past the box's low corner, in the ring about it.
    c = (np.stack([x, y], axis=1) + 0.5 - past
         + np.asarray(m.tau_lines.shear) * (height[k] - bmin[2])[:, None])
    c = (c + past) % ring - past
    points = np.column_stack([bmin[:2] + c * texel, height[k]])
    toward = lmh.sun_direction(az, el)
    want = depth_toward(sigma.astype(np.float64), bmin, bmax, periodic, z,
                        points, toward)
    got = tau.ravel()
    assert (want > 0.5).sum() > 500 and (want == 0.0).sum() > 100
    np.testing.assert_allclose(got, want, rtol=0.02, atol=0.02)


@gpu
@pytest.mark.parametrize("sun_el", [60.0, 12.0])
def test_a_line_through_thin_cloud_all_the_way(device, sun_el):
    """A line stops at each of the grid's levels as well as at each step, all
    the way down a tall field with thin cloud in every voxel, and does not
    run into its loop's cap (the marcher raises where one does). The depth
    is sigma times the height above over the sine, but for the half voxel
    over which the cloud fades out at the box's top."""
    sigma = np.full((16, 16, 384), 1e-4, np.float32)
    m, light = marcher(device, sigma, (50.0, 50.0, 25.0), True, 33.0, sun_el,
                       photons=1 << 12)
    m = lmh.LightMarcher(m.baker, light, liquid=scattering.liquid(),
                         tau_divisor=1)
    tau = m.read_tau()
    levels = m.tau_lines.levels
    assert levels >= 384
    voxel = 1e-4 * 25.0 / math.sin(math.radians(sun_el))
    want = voxel * 384 * (1.0 - (np.arange(levels) + 0.5) / levels)
    np.testing.assert_allclose(tau, np.broadcast_to(want, tau.shape),
                               rtol=2e-3, atol=0.25 * voxel)


def grid_and_march_at(m, points):
    """The optical depth toward the sun at `points` (n, 3) as the march reads
    it from its grid, and as marched there in steps of a quarter voxel."""
    import wgpu
    from cloudyview.soar import shader
    f, d, n = m.field, m.device, len(points)
    code = shader.assemble("lightmarch") + """
@compute @workgroup_size(64)
fn at_points(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= arrayLength(&lm_out)) { return; }
    let p = lm_out[gid.x].xyz;
    lm_out[gid.x] = vec4<f32>(lm_tau_grid(p), lm_tau_to(p, u.sun_dir, MC_FAR),
                              0.0, 0.0);
}
"""
    module = d.create_shader_module(code=shader.specialize(
        code, periodic=f.periodic, nested=False, tone_map=False,
        uneven_levels=f.uneven, field_bricks=f.store.bricks))
    pipeline = d.create_compute_pipeline(
        layout=d.create_pipeline_layout(bind_group_layouts=[
            f.scene_layout, f.empty_layout, m.layout]),
        compute={"module": module, "entry_point": "at_points"})
    out = d.create_buffer_with_data(
        data=np.column_stack([points, np.zeros(n)]).astype(np.float32).tobytes(),
        usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC)
    f.write_uniforms(m.light.sun_azimuth, m.light.sun_elevation)
    d.queue.write_buffer(m.params_buf, 0, m._params(
        (1, 1), sub=1, step_voxels=0.25, seed=0).tobytes())
    enc = d.create_command_encoder()
    cp = enc.begin_compute_pass()
    cp.set_pipeline(pipeline)
    cp.set_bind_group(0, f.scene_group(light_tau=m.tau_tex))
    cp.set_bind_group(1, f.empty_group)
    cp.set_bind_group(2, m.march_group(out))
    cp.dispatch_workgroups(-(-n // 64))
    cp.end()
    d.queue.submit([enc.finish()])
    got = np.frombuffer(d.queue.read_buffer(out), np.float32).reshape(n, 4)
    return got[:, 0].astype(np.float64), got[:, 1].astype(np.float64)


@gpu
@pytest.mark.parametrize("uneven", [False, True])
@pytest.mark.parametrize("sun_el", [45.0, 25.0, 10.0])
def test_lines_by_the_walls_of_an_open_field(device, monkeypatch, sun_el,
                                             uneven):
    """Between two of the grid's levels a point by a side of the box reads
    its own line at both, though the line has left the box by one of them:
    the light there is no worse than from a grid of places, in a field with
    cloud cut by both walls. A ring with one texel past each side had the
    line of the opposite wall there, and put its cloud in the way."""
    rng = np.random.default_rng(3)
    blocks = rng.uniform(0.0, 1.0, (10, 10, 24)).repeat(4, 0).repeat(4, 1)
    sigma = np.where(blocks > 0.6, 0.012, 0.0).astype(np.float32)
    z = 25.0 + np.cumsum(np.linspace(35.0, 65.0, 24)) if uneven else None
    x, y, up = (v.ravel() for v in np.meshgrid(
        (np.arange(100) + 0.5) * 20.0, (np.arange(16) + 0.5) * 125.0,
        np.arange(103.0, 1100.0, 25.0), indexing="ij"))
    points = np.column_stack([x, y, up])
    zones = {"far wall": x < 200.0, "middle": (x > 500.0) & (x < 1500.0),
             "the sun's wall": x > 1900.0}
    errors = {}
    for kind, limit in (("places", -1.0), ("lines", lmh.LINES_SHEAR)):
        monkeypatch.setattr(lmh, "LINES_SHEAR", limit)
        m, _ = marcher(device, sigma, (50.0, 50.0, 50.0), False, 90.0, sun_el,
                       z_levels=z, photons=1 << 12)
        assert (m.tau_lines is None) == (kind == "places")
        read, marched = grid_and_march_at(m, points)
        off = np.abs(np.exp(-read) - np.exp(-marched))
        errors[kind] = {name: off[at].mean() for name, at in zones.items()}
    for name in zones:
        assert errors["lines"][name] < 1.05 * errors["places"][name], errors


@gpu
@pytest.mark.parametrize("uneven", [False, True])
def test_no_band_for_each_level_under_a_low_sun(device, uneven):
    """Under a sun 6 degrees up a line to it goes some 500 m from one of the
    grid's levels to the next, over which cloud 400 m across is anything but
    even. Half way between two levels the depth read is off the marched one by
    2.4 times what it is at them. Read along the line alone it was off by 5
    times as much, and near cloud had a band for every level."""
    x, up = (np.arange(48) + 0.5) * 50.0, (np.arange(32) + 0.5) * 50.0
    waves = (np.sin(2 * np.pi * x / 800.0)[:, None]
             + np.sin(2 * np.pi * up / 800.0)[None, :])
    sigma = np.repeat(np.maximum(waves, 0.0)[:, None, :] * 0.004, 40,
                      axis=1).astype(np.float32)
    z = 25.0 + np.cumsum(np.linspace(45.0, 55.0, 32)) if uneven else None
    m, _ = marcher(device, sigma, (50.0, 50.0, 50.0), True, 90.0, 6.0,
                   z_levels=z, photons=1 << 12)
    levels = m.tau_lines.levels
    assert levels == 32
    f = m.field
    middle = (np.arange(levels) + 0.5) / levels
    if uneven:
        height = np.interp(middle * 32 - 0.5, np.arange(32), z)
    else:
        height = f.bmin[2] + middle * (f.bmax[2] - f.bmin[2])
    x, y = (v.ravel() for v in np.meshgrid(
        (np.arange(48) + 0.37) * 50.0, (np.arange(40) + 0.71) * 50.0))
    off = {}
    for name, up in (("at", height[8:24]),
                     ("between", (height[8:24] + height[9:25]) / 2)):
        points = np.column_stack([np.tile(x, 16), np.tile(y, 16),
                                  np.repeat(up, x.size)])
        read, marched = grid_and_march_at(m, points)
        off[name] = np.sqrt(np.mean((read - marched) ** 2))
    assert off["between"] < 3.0 * off["at"], off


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
    state = SceneState(bmin=[0.0, 0.0, 500.0], bmax=bmax, periodic=True,
                       ocean_enabled=True)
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
                       periodic=True,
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
@pytest.mark.parametrize("draws, dark", [(None, "none"), (1, "many")])
def test_the_sea_in_air_has_no_dark_pixels_in_a_frame(device, monkeypatch,
                                                      draws, dark):
    """One frame at one ray a pixel, in air over an empty tiled field,
    looking 3 degrees down toward the sun's side over a sea in a light
    wind: the way on from the sea is one of LM_SEA_LOOKS facets drawn
    (seasky.wgsl), and no pixel of the sea is under a fifth of its own mean
    over 32 frames, which is how a pixel looks whose one facet gave no way
    on and lost its reflected sky. Measured over 8 frames (Radeon,
    2026-12-20, when four were drawn): 0 in each of them, and 19 to 31 of
    1792 with one draw, which the second case holds the scene to so that the
    first cannot pass for want of dots."""
    from cloudyview.soar import shader
    if draws is not None:
        line = "const LM_SEA_LOOKS: u32 = "
        whole = shader.assemble

        def assembled(program):
            source = whole(program)
            if program != "lightmarch":
                return source
            at = source.index(line)
            end = source.index(";", at)
            return source[:at] + f"{line}{draws}u" + source[end:]
        monkeypatch.setattr(shader, "assemble", assembled)
    sun_az, sun_el, size, wind = 40.0, 30.0, (64, 48), 5.0
    sigma = np.zeros((16, 16, 8), np.float32)
    field = lbk.FieldOnDevice(sigma, bmin=(0.0, 0.0, 500.0),
                              bmax=(800.0, 800.0, 700.0), periodic=True,
                              ice_fraction=None, device=device)
    baker = lbk.LightBaker(field)
    liquid = scattering.liquid()
    air = atmosphere.Air(
        haze_dry=0.3 / atmosphere.HAZE_HEIGHT_M
        / float(atmosphere.haze_growth(0.6)), relative_humidity=0.6)
    light = baker.bake(sun_azimuth=sun_az, sun_elevation=sun_el,
                       sun_irradiance=SUN, liquid=liquid, air=air,
                       photons=1 << 14, rounds=2, wind_speed=wind)
    m = lmh.LightMarcher(baker, light, liquid=liquid)
    v = view((0.0, 0.0, 50.0), sun_az, -3.0, 40.0, size, sun_az, sun_el)
    lum = np.array([0.2126, 0.7152, 0.0722])
    frames = [m.render(v, seed=s, wind_speed=wind, sun_disc=False,
                       sub=1).radiance.astype(np.float64) @ lum
              for s in range(32)]
    mean = np.mean(frames, axis=0)
    w, h = size
    rows = (np.arange(h) + 0.5)[:, None] * np.ones((1, w))
    cols = np.ones((h, 1)) * (np.arange(w) + 0.5)[None, :]
    sea = ray_directions(v, np.stack([cols, rows], axis=-1))[..., 2] < -0.01
    assert sea.sum() > 1500
    counts = [int(((f < 0.2 * mean) & sea).sum()) for f in frames[:8]]
    if dark == "none":
        assert max(counts) <= 4, counts
    else:
        assert min(counts) >= 10, counts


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


def test_a_grid_with_a_slab_not_written_is_refused(device, monkeypatch):
    """A job the driver ends part-way is reported as done, so lm_tau counts
    the threads that wrote and the host holds the total against the grid's
    (odd in z here, where the last thread of a row writes one texel). A
    fill with one slab's job left out raises and gives no grid."""
    from wgpu.backends.wgpu_native import GPUComputePassEncoder
    sigma = np.full((40, 24, 17), 0.01, np.float32)
    m, _ = marcher(device, sigma, (50.0, 50.0, 50.0), False, 30.0, 40.0)
    cz, cy, cx = m.tau_tex.size
    assert cz % 2 == 1
    counts = np.frombuffer(device.queue.read_buffer(m.capped_buf), np.uint32)
    assert int(counts[lmh.WRITTEN_WORD]) == cx * cy * (cz + 1) // 2
    assert not counts[:len(lmh.CAPPED)].any()

    dispatch = GPUComputePassEncoder.dispatch_workgroups
    calls = []

    def all_but_the_second(self, *groups):
        calls.append(groups)
        if len(calls) != 2:
            dispatch(self, *groups)

    monkeypatch.setattr(GPUComputePassEncoder, "dispatch_workgroups",
                        all_but_the_second)
    with pytest.raises(RuntimeError, match="pairs of texels were written"):
        m._sun_tau()
    assert len(calls) >= 2


def test_an_even_light_not_written_is_refused(device, monkeypatch):
    """lm_even counts the cells it wrote, every slab adding its own, and the
    host holds the total against the cells. With the first slab's job left
    out, as a driver that ends it part-way leaves it, no marcher is made."""
    from wgpu.backends.wgpu_native import GPUComputePassEncoder
    sigma = np.full((40, 24, 17), 0.01, np.float32)
    m, light = marcher(device, sigma, (50.0, 50.0, 50.0), False, 30.0, 40.0)
    counts = np.frombuffer(device.queue.read_buffer(m.capped_buf), np.uint32)
    assert int(counts[lmh.EVEN_WRITTEN_WORD]) == int(np.prod(m.baker.cell_dims))

    dispatch = GPUComputePassEncoder.dispatch_workgroups
    sun_tau = lmh.LightMarcher._sun_tau
    after_the_grid = []

    def grid_then_mark(self):
        made = sun_tau(self)
        after_the_grid.append(0)
        return made

    def all_but_the_even(self, *groups):
        if after_the_grid:
            after_the_grid[0] += 1
            if after_the_grid[0] == 1:
                return
        dispatch(self, *groups)

    monkeypatch.setattr(lmh.LightMarcher, "_sun_tau", grid_then_mark)
    monkeypatch.setattr(GPUComputePassEncoder, "dispatch_workgroups",
                        all_but_the_even)
    with pytest.raises(RuntimeError, match="of its .* cells were written"):
        lmh.LightMarcher(m.baker, light, liquid=scattering.liquid())
