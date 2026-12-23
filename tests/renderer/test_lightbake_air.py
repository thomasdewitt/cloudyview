"""witness's light bake in air (shader/lightbake.wgsl, the head's "The air").

The checks: in air that absorbs nothing, over a cloud that absorbs nothing,
every bit of the sun's light leaves by the top, the floor or the period's
wall, and over the sea what the sea keeps is what reaches it less what it
sends back up; over an empty field the air's profile and what leaves are those of
an independent Monte Carlo of the same air, written here in numpy, one
channel at a time and without the bake's shared paths or colour weights;
and light that leaves an empty box by its floor past a tile's side is
back in the tile, the air's grid under the box even across it, its
columns averaging to the profile.
"""

import dataclasses
import math

import numpy as np
import pytest

from cloudyview import atmosphere, levels, scattering
from cloudyview.soar import lightbake as lbk
from tests.conftest import soar_gpu_adapter

gpu = pytest.mark.skipif(soar_gpu_adapter() is None,
                         reason="needs a real GPU adapter")
VOXEL = 50.0
# The box's floor; the air's is z = 0.
FLOOR_Z = 1000.0
SUN = (150.0, 40.0)
E = (1.0, 1.0, 1.0)


@pytest.fixture(scope="module")
def device():
    if soar_gpu_adapter() is None:
        pytest.skip("needs a real GPU adapter")
    import wgpu
    return wgpu.gpu.request_adapter_sync(
        power_preference="high-performance").request_device_sync()


def field_on(device, sigma, periodic):
    return lbk.FieldOnDevice(
        sigma, bmin=(0.0, 0.0, FLOOR_Z),
        bmax=(sigma.shape[0] * VOXEL, sigma.shape[1] * VOXEL,
              FLOOR_Z + sigma.shape[2] * VOXEL),
        periodic=periodic, device=device)


def lossless(phase):
    return dataclasses.replace(phase, coalbedo=np.zeros(3))


def hazy(haze_albedo=atmosphere.HAZE_ALBEDO):
    # Haze of optical depth 0.3 at the floor's humidity, molecules as they are.
    return atmosphere.Air(haze_dry=0.3 / atmosphere.HAZE_HEIGHT_M
                          / float(atmosphere.haze_growth(0.6)),
                          relative_humidity=0.6, haze_albedo=haze_albedo)


def lumpy(shape, seed):
    rng = np.random.default_rng(seed)
    sigma = np.zeros(shape, np.float32)
    for _ in range(4):
        c = [rng.integers(2, n - 2) for n in shape]
        cube = tuple(slice(max(0, a - 3), a + 4) for a in c)
        sigma[cube] = 0.004 + rng.random(sigma[cube].shape) * 0.02
    return sigma


def test_a_light_says_which_haze_it_was_asked_for():
    # Two airs with the same haze extinction, made from different dry haze
    # and humidity: the bake takes them alike, and a light tells them apart.
    moist = atmosphere.Air(haze_dry=5e-5, relative_humidity=0.8)
    dry = atmosphere.Air(
        haze_dry=5e-5 * float(atmosphere.haze_growth(0.8)),
        relative_humidity=0.0)
    a, b = lbk.air_description(moist), lbk.air_description(dry)
    assert math.isclose(a["haze"], b["haze"], rel_tol=1e-12)
    assert (a["haze_dry"], a["relative_humidity"]) == (5e-5, 0.8)
    assert a != b


@gpu
@pytest.mark.parametrize("periodic", [False, True])
def test_the_suns_light_all_leaves_lossless_air(device, periodic):
    sigma = lumpy((32, 32, 16), seed=4)
    field = field_on(device, sigma, periodic)
    light = lbk.LightBaker(field).bake(
        sun_azimuth=SUN[0], sun_elevation=SUN[1], sun_irradiance=E,
        liquid=lossless(scattering.liquid()),
        air=hazy(haze_albedo=(1.0, 1.0, 1.0)),
        margin=None if periodic else 3000.0,
        photons=1 << 22, rounds=8, seed=3)
    s = light.stats["sun"]
    assert s["violations"] == 0 and s["cut"] == 0
    leaving = {k: np.asarray(v) for k, v in s["leaving"].items()}
    if periodic:
        assert np.all(leaving["wall"] == 0)
    total = leaving["top"] + leaving["floor"] + leaving["wall"]
    mu = math.sin(math.radians(SUN[1]))
    np.testing.assert_allclose(total, mu * np.asarray(E), rtol=2e-3)
    # The cloud's light was tallied, and the air's.
    assert light.sun[light.complete].max() > 0
    assert light.profile.shape == (lbk.LEVELS, 3)
    assert np.all(light.profile[:8] > 0)
    # The air's grid, of the clear air beside the cloud.
    assert np.all(np.isfinite(light.air_grid))
    assert np.all(light.air_grid[:, :, :4] > 0)


@gpu
@pytest.mark.parametrize("periodic", [False, True])
def test_over_the_sea_the_light_it_keeps_is_the_rest(device, periodic):
    """The same lossless air and cloud over the sea at 5 m/s: what leaves
    by the top and the wall and what the sea keeps (what reaches the floor
    less what the sea sends back up) is the sun's; the sea sends back a few
    per cent; and its light is in the cloud and the air."""
    sigma = lumpy((32, 32, 16), seed=4)
    field = field_on(device, sigma, periodic)
    baker = lbk.LightBaker(field)
    kw = dict(sun_azimuth=SUN[0], sun_elevation=SUN[1], sun_irradiance=E,
              liquid=lossless(scattering.liquid()),
              air=hazy(haze_albedo=(1.0, 1.0, 1.0)),
              margin=None if periodic else 3000.0,
              photons=1 << 22, rounds=8, seed=3)
    light = baker.bake(**kw, wind_speed=5.0)
    black = baker.bake(**kw)
    assert light.wind_speed == 5.0 and black.wind_speed is None
    s = light.stats["sun"]
    assert s["violations"] == 0 and s["cut"] == 0
    leaving = {k: np.asarray(v) for k, v in s["leaving"].items()}
    total = (leaving["top"] + leaving["wall"] + leaving["floor"]
             - leaving["sea"])
    mu = math.sin(math.radians(SUN[1]))
    np.testing.assert_allclose(total, mu * np.asarray(E), rtol=2e-3)
    back = leaving["sea"] / leaving["floor"]
    assert np.all((back > 0.02) & (back < 0.15)), back
    assert np.all(np.asarray(black.stats["sun"]["leaving"]["sea"]) == 0)
    # The sea's light, up from below: more in the cloud and in the lowest
    # air than over the black floor.
    lum = np.array([0.2126, 0.7152, 0.0722])
    assert (light.sun[light.complete] @ lum).sum() > \
        (black.sun[black.complete] @ lum).sum()
    assert np.all(light.profile[:4] @ lum > black.profile[:4] @ lum)


@gpu
def test_an_open_box_of_clear_air_is_the_tiled_column(device):
    """An open field's box with no cloud in it is clear air like any other:
    its light is the tiled clear column's, over the sea too, and nothing
    is let go at the period's wall, since only light that has scattered
    off the box's cloud is (the head of lightbake.wgsl, The air). Marked
    on entering the box instead, as before 2026-12-17, TWP-ICE's box
    emptied of its cloud held 0.58 to 0.91 of the column level by level
    (benchmarking/2026-12-16-witness/clear_column.py). One voxel of ice
    does mark the light it scatters, which then leaves by the wall."""
    box = dict(bmin=(0.0, 0.0, 0.0), bmax=(20000.0, 20000.0, 8000.0))
    kw = dict(sun_azimuth=SUN[0], sun_elevation=SUN[1], sun_irradiance=E,
              liquid=scattering.liquid(), air=hazy(), photons=1 << 23,
              rounds=8, seed=7, wind_speed=5.0)
    lum = np.array([0.2126, 0.7152, 0.0722])
    clear = np.zeros((8, 8, 4), np.float32)
    lights = {}
    for periodic in (False, True):
        field = lbk.FieldOnDevice(clear, periodic=periodic, device=device,
                                  **box)
        lights[periodic] = lbk.LightBaker(field).bake(
            **kw, margin=None if periodic else 2000.0)
    open_, tiled = lights[False], lights[True]
    for light in (open_, tiled):
        assert light.stats["sun"]["violations"] == 0
        assert light.stats["sun"]["cut"] == 0
    assert np.all(np.asarray(open_.stats["sun"]["leaving"]["wall"]) == 0)
    # The profile in groups of levels (250 m) to the box's top, each within
    # four of its standard errors of the column's.
    for a, b in [(0, 4), (4, 12), (12, 32)]:
        got = (open_.profile[a:b] @ lum).mean()
        want = (tiled.profile[a:b] @ lum).mean()
        se = math.sqrt(np.sum(open_.profile_se[a:b] ** 2)
                       + np.sum(tiled.profile_se[a:b] ** 2)) / (b - a)
        assert abs(got - want) < 4 * se, (a, b, got / want, se / want)
    # One voxel of ice in the middle of the box.
    sigma = clear.copy()
    sigma[4, 4, 1] = 0.002
    ice = (sigma > 0).astype(np.float32)
    field = lbk.FieldOnDevice(sigma, periodic=False, ice_fraction=ice,
                              device=device, **box)
    light = lbk.LightBaker(field).bake(**kw, ice=scattering.ice(),
                                       margin=2000.0)
    assert np.all(np.asarray(light.stats["sun"]["leaving"]["wall"]) > 0)


def test_the_sea_needs_the_air(device):
    sigma = np.zeros((8, 8, 4), np.float32)
    baker = lbk.LightBaker(field_on(device, sigma, True))
    with pytest.raises(ValueError, match="under the air"):
        baker.bake(sun_azimuth=SUN[0], sun_elevation=SUN[1],
                   sun_irradiance=E, liquid=scattering.liquid(),
                   photons=1 << 10, rounds=2, wind_speed=5.0)


def numpy_air(air: atmosphere.Air, channel: int, mu0: float, photons: int,
              level_dz: float, levels: int, floor_z: float, seed: int):
    """The flux of scattered light, averaged over each level, and the
    irradiance leaving by the top and reaching the floor, per unit of the
    sun's irradiance, in horizontally uniform air over a black floor: one
    channel, every photon followed until it leaves, the flux by the
    collision estimator (a collision's incoming weight over the extinction
    there) from the second collision on."""
    rng = np.random.default_rng(seed)
    beta = np.array([air.rayleigh[channel], air.haze_most()])
    height = np.array([air.rayleigh_height, air.haze_height])
    albedo = np.array([1.0, air.haze_albedo[channel]])

    def first_from_top(mu):
        tau = rng.exponential(size=(2, mu.size))
        return height[:, None] * np.log(beta[:, None] * height[:, None]
                                        / (mu[None] * tau))

    def distance(z, mu):
        """Per scatterer, the distance along the ray to its next event."""
        tau = rng.exponential(size=(2, z.size))
        local = beta[:, None] * np.exp(-z[None] / height[:, None])
        q = tau / local * mu[None] / height[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            far = -height[:, None] / mu[None] * np.log1p(-q)
            flat = tau / local
        t = np.where(np.abs(q) < 1e-9, flat, far)
        return np.where(q >= 1.0, np.inf, t)

    w = np.ones(photons)
    d = np.stack([np.sqrt(1 - mu0 ** 2) * np.ones(photons), np.zeros(photons),
                  -mu0 * np.ones(photons)], axis=1)
    zs = first_from_top(np.full(photons, mu0))
    kind = np.argmax(zs, axis=0)
    z = zs.max(axis=0)
    alive = z > floor_z
    floor = float(np.sum(w[~alive]))
    top = 0.0
    tally = np.zeros(levels)
    first = True
    z, w, d, kind = z[alive], w[alive], d[alive], kind[alive]
    while z.size:
        if not first:
            ext = (beta[:, None] * np.exp(-z[None] / height[:, None])).sum(0)
            k = np.floor((z - floor_z) / level_dz).astype(int)
            ok = (k >= 0) & (k < levels)
            np.add.at(tally, k[ok], (w / ext)[ok])
        first = False
        w = w * albedo[kind]
        # The new direction: Rayleigh or Henyey-Greenstein about the old.
        xi = rng.random(z.size)
        zr = 2.0 * (2.0 * xi - 1.0)
        root = np.cbrt(zr + np.sqrt(zr * zr + 1.0))
        cos_r = root - 1.0 / root
        g = air.haze_g
        r = (1 - g * g) / (1 - g + 2 * g * xi)
        cos_h = (1 + g * g - r * r) / (2 * g)
        c = np.clip(np.where(kind == 0, cos_r, cos_h), -1.0, 1.0)
        phi = 2 * np.pi * rng.random(z.size)
        a = np.where(np.abs(d[:, 2:3]) < 0.9, [[0, 0, 1.0]], [[1.0, 0, 0]])
        u1 = np.cross(d, a)
        u1 /= np.linalg.norm(u1, axis=1, keepdims=True)
        u2 = np.cross(d, u1)
        sn = np.sqrt(1 - c * c)[:, None]
        d = (c[:, None] * d + sn * (np.cos(phi)[:, None] * u1
                                    + np.sin(phi)[:, None] * u2))
        t = distance(z, d[:, 2])
        kind = np.argmin(t, axis=0)
        t = t.min(axis=0)
        z_next = z + d[:, 2] * t
        up = ~np.isfinite(t) & (d[:, 2] >= 0)
        down = (~np.isfinite(t) & (d[:, 2] < 0)) | (np.isfinite(t)
                                                   & (z_next <= floor_z))
        top += float(np.sum(w[up]))
        floor += float(np.sum(w[down]))
        keep = ~(up | down)
        z, w, d, kind = z_next[keep], w[keep], d[keep], kind[keep]
    # Each photon stands for mu0 / photons of irradiance per unit area.
    per = mu0 / photons
    return tally * per / level_dz, top * per, floor * per


@gpu
def test_clear_air_is_the_numpy_walks(device):
    air = hazy()
    sigma = np.zeros((16, 16, 8), np.float32)
    field = field_on(device, sigma, periodic=True)
    light = lbk.LightBaker(field).bake(
        sun_azimuth=SUN[0], sun_elevation=SUN[1], sun_irradiance=E,
        liquid=scattering.liquid(), air=air, photons=1 << 24, rounds=8,
        seed=5)
    mu0 = math.sin(math.radians(SUN[1]))
    s = light.stats["sun"]
    assert s["violations"] == 0 and s["cut"] == 0
    # Levels (250 m) to 7 km, where both walks scatter often enough to
    # agree to a few tenths of a percent; above, the numpy walk's noise is
    # a percent or more.
    groups = [(0, 4), (4, 12), (12, 28)]
    for channel in range(3):
        flux, top, floor = numpy_air(
            air, channel, mu0, 1 << 22, lbk.LEVEL_DZ, lbk.LEVELS,
            0.0, seed=10 + channel)
        mine = light.profile[:, channel]
        for a, b in groups:
            want = flux[a:b].mean()
            got = mine[a:b].mean()
            assert abs(got / want - 1) < 0.015, (channel, a, b, got, want)
        np.testing.assert_allclose(s["leaving"]["top"][channel], top,
                                   rtol=0.01)
        np.testing.assert_allclose(s["leaving"]["floor"][channel], floor,
                                   rtol=0.003)


@gpu
def test_light_leaving_the_box_past_the_tiles_side_is_back_in_it(device,
                                                                 tmp_path):
    # A 1 km tile under a box 2 km tall from 1 km up, the sun at 60 degrees
    # from -x: every unscattered photon crosses the empty box in jumps over
    # many cells, 1.15 km along +x, and leaves by its floor past the tile's
    # side. Back in the tile, the light under the box is even across it; left
    # outside, the air took it in again at the tile's side, twice the mean
    # in the first columns.
    sigma = np.zeros((16, 16, 40), np.float32)
    field = lbk.FieldOnDevice(sigma, bmin=(0.0, 0.0, 1000.0),
                              bmax=(1000.0, 1000.0, 3000.0), periodic=True,
                              device=device)
    light = lbk.LightBaker(field).bake(
        sun_azimuth=270.0, sun_elevation=60.0, sun_irradiance=E,
        liquid=scattering.liquid(), air=hazy(), grid_m=100.0,
        photons=1 << 22, rounds=8, seed=11)
    grid, se = light.air_grid, light.air_grid_se
    assert grid.shape[:2] == (10, 10) and light.air_grid_cell == (100.0, 100.0)
    levels = grid.shape[2]
    # The two take points of the photons' ways of their own (LbWay), so they
    # agree within their noise, some 0.4 % here.
    np.testing.assert_allclose(grid.mean(axis=(0, 1)),
                               light.profile[:levels], rtol=2e-2)
    lum = grid @ lbk.LUM
    for k in range(4):                  # the levels under the box
        columns = lum[:, :, k].mean(axis=1)
        noise = np.sqrt((se[:, :, k] ** 2).mean(axis=1) / lum.shape[1])
        z = (columns - columns.mean()) / noise
        assert np.abs(z).max() < 5, (k, columns / columns.mean())

    path = tmp_path / "light.npz"
    light.save(path)
    back = lbk.BakedLight.load(path)
    np.testing.assert_array_equal(back.air_grid, grid)
    np.testing.assert_array_equal(back.air_grid_se, se)
    assert (back.air_grid_cell, back.air_grid_lo) == (
        light.air_grid_cell, light.air_grid_lo)



def single_scattered(rayleigh: float, height: float, mu0: float,
                     levels: int, level_dz: float, mu_cut: float) -> np.ndarray:
    """The scalar flux of light scattered once by molecules alone, travelling
    at least mu_cut from level (|mu| >= mu_cut), averaged over each level,
    per unit of the sun's irradiance: a plane-parallel exponential
    atmosphere over a floor that takes all it gets. From a height z' the
    light reaching z along cosine mu is k(z') exp(-tau(z') / mu0) p
    exp(-|tau(z') - tau(z)| / mu) / mu per unit height; over the azimuth
    Rayleigh's phase function is A + B mu^2, and the integral of
    mu^(n-2) exp(-a / mu) over mu from mu_cut to 1 is
    E_n(a) - mu_cut^(n-1) E_n(a / mu_cut)."""
    from scipy import integrate, special
    a = 3 / 8 * (1 + 0.5 * (1 - mu0 ** 2))
    b = 3 / 8 * (1.5 * mu0 ** 2 - 0.5)

    def tau(z):
        return rayleigh * height * math.exp(-z / height)

    def over_mu(n, d):
        if d == 0.0:
            # E_1 - E_1(d / mu_cut) -> ln(1 / mu_cut); E_3(0) = 1/2.
            return -math.log(mu_cut) if n == 1 else 0.5 * (1 - mu_cut ** 2)
        return special.expn(n, d) - mu_cut ** (n - 1) * special.expn(
            n, d / mu_cut)

    def phi(z):
        tz = tau(z)

        def f(zp):
            d = abs(tau(zp) - tz)
            beam = rayleigh * math.exp(-zp / height - tau(zp) / mu0)
            return beam * (a * over_mu(1, d) + b * over_mu(3, d))
        below = integrate.quad(f, 0.0, z, limit=200)[0] if z > 0 else 0.0
        above = integrate.quad(f, z, z + 30 * height, limit=200)[0]
        return below + above

    x, w = np.polynomial.legendre.leggauss(6)
    out = np.zeros(levels)
    for k in range(levels):
        zs = (k + 0.5 + 0.5 * x) * level_dz
        out[k] = 0.5 * float(np.sum(w * [phi(z) for z in zs]))
    return out


@gpu
def test_thin_air_over_long_stretches_is_single_scattering(device):
    # Molecules alone at a thousandth of their extinction (optical depth
    # 2e-4 overall in blue): the profile holds light scattered once, within
    # a part in a thousand, and a photon's stretches run for tens to
    # thousands of km. Within some 5 degrees of level, in air this thin, a
    # photon's path in its level runs to thousands of km and the estimate has
    # too heavy a tail to compare in a test. Compared: the light more than
    # 14.5 degrees from level (the profile's direction bins with |mu| >=
    # 0.25).
    air = atmosphere.Air(haze_dry=0.0, relative_humidity=0.6,
                         rayleigh=tuple(1e-3 * np.asarray(atmosphere.RAYLEIGH)))
    sigma = np.zeros((16, 16, 8), np.float32)
    field = field_on(device, sigma, periodic=True)
    light = lbk.LightBaker(field).bake(
        sun_azimuth=SUN[0], sun_elevation=SUN[1], sun_irradiance=E,
        liquid=scattering.liquid(), air=air, photons=1 << 26, rounds=8,
        seed=7)
    s = light.stats["sun"]
    assert s["violations"] == 0 and s["cut"] == 0
    mu0 = math.sin(math.radians(SUN[1]))
    mu_cut = 0.25
    edges = np.linspace(-1.0, 1.0, lbk.MU_BINS + 1)
    steep = (edges[:-1] >= mu_cut - 1e-9) | (edges[1:] <= -mu_cut + 1e-9)
    solid = 4 * math.pi / (lbk.MU_BINS * lbk.PHI_BINS)
    flux = light.profile_radiance[:, steep].sum(axis=(1, 2)) * solid
    groups = [(0, 4), (4, 8), (8, 24), (24, 64), (64, 100), (100, 160)]
    for channel in range(3):
        want = single_scattered(air.rayleigh[channel], air.rayleigh_height,
                                mu0, lbk.LEVELS, lbk.LEVEL_DZ, mu_cut)
        got = flux[:, channel]
        # Over seeds the groups scatter by some 1.5 % (the photons that
        # scatter at all are 2e-4 of them).
        for a, b in groups:
            ratio = got[a:b].mean() / want[a:b].mean()
            assert abs(ratio - 1) < 0.05, (channel, a, b, ratio)


# The tally of a way (LbWay) alone, on stretches made by hand: a test's entry
# point joined to the bake's own shader. Every invocation tallies the same
# stretch with a stream of its own, so the counters' mean is held to its exact
# lengths.
WAY_KERNEL = """
@compute @workgroup_size(64)
fn lb_test_way(@builtin(global_invocation_id) gid: vec3<u32>) {
    var ln = lb_lanes[0];
    ln.photon = gid.x;
    var rng = mc_stream(gid.x, 0u, 5u);
    var way = LbWay(0.0, 0.0, vec3<f32>(0.0), vec3<f32>(0.0), 0.0, 0u,
                    vec4<f32>(0.0), vec4<f32>(0.0));
    if (ln.air_t > 0.0) {
        // In two parts, as a walk's steps come.
        for (var i = 0u; i < 2u; i = i + 1u) {
            let part = ln.air_t * select(0.7, 0.3, i == 0u);
            let x = lb_way_grow(&way, &rng, &ln, part, true);
            if (x >= 0.0) {
                way.w = lb_weight_at(&ln, ln.s + x, false);
            }
            ln.pos = ln.pos + ln.dir * part;
            ln.s = ln.s + part;
        }
    } else {
        lb_way_up(&ln, &rng, &way);
    }
    if (way.length > 0.0) {
        lb_way_tally(&ln, &rng, &way);
    }
}
"""
WAYS = 1 << 16              # invocations
# Two periods: one of a few columns, and one as wide as stratified's (102.4
# km) in columns that are not a round number of metres.
PERIODS = {
    "narrow": dict(period=(8000.0, 6000.0), lo=(-50.0, 20.0),
                   dims=(8, 8, 16)),
    "wide": dict(period=(102400.0, 102400.0), lo=(-50.0, -50.0),
                 dims=(102, 102, 16)),
}


def unit(*v):
    v = np.asarray(v, np.float64)
    return v / np.linalg.norm(v)


def profile_stretches(cfg):
    """(name, start, direction, length): level, and a float's spacing from
    level, near the top and near the ground; grazing down from just above
    the top; starting on a level's and two columns' bounds at once, each
    way; and, with no length, leaving for good, straight up and slanting.
    Starts are placed by their fraction of the period."""
    lo = np.asarray(cfg["lo"], np.float32)
    cell = (np.asarray(cfg["period"], np.float32)
            / np.asarray(cfg["dims"][:2], np.float32))

    def at(fx, fy, z):
        return np.array([lo[0] + fx * cfg["period"][0],
                         lo[1] + fy * cfg["period"][1], z], np.float32)
    # On a column's bound as the shader puts it, in float32.
    on = np.array([lo[0] + cell[0] * np.float32(3),
                   lo[1] + cell[1] * np.float32(2), 1000.0], np.float32)
    flat = unit(math.cos(0.3), math.sin(0.3), 0.0)
    return [
        ("level, near the top", at(0.9, 0.85, 39990.0), flat, 3e6),
        ("level, at the ground", at(0.9, 0.85, 5.0), flat, 3e6),
        ("a float's spacing from level, down near the top",
         at(0.95, 0.9, 39750.05), unit(math.cos(0.3), math.sin(0.3), -6e-8),
         3e6),
        ("a float's spacing from level, up at the ground",
         at(0.95, 0.9, 249.95), unit(math.cos(0.3), math.sin(0.3), 6e-8),
         3e6),
        ("grazing down from above the top", at(0.97, 0.6, 40000.5),
         unit(math.cos(1.0), math.sin(1.0), -6.1e-4), 3e7),
        ("on three bounds, going up", on, unit(0.48, 0.36, 0.8), 3000.0),
        ("on three bounds, going down", on, unit(-0.48, -0.36, -0.8), 3000.0),
        ("straight up", at(0.31, 0.47, 10.0), np.array([0.0, 0.0, 1.0]), 0.0),
        ("up at a slant", at(0.31, 0.47, 2010.0), unit(0.8, 0.5, 0.33), 0.0),
    ]


def profile_exact(start, d, length, cfg):
    """The stretch's length in each level and in each column of the grid's
    levels, and the number of pieces in each, from its float32 start and
    direction in float64; the columns' bounds float32 as the shader's."""
    p = start.astype(np.float64)
    d = d.astype(np.float64)
    dz, levels = lbk.LEVEL_DZ, lbk.LEVELS
    nx, ny, gl = cfg["dims"]
    lo = np.asarray(cfg["lo"], np.float32)
    cell = (np.asarray(cfg["period"], np.float32)
            / np.asarray(cfg["dims"][:2], np.float32))
    top, gtop = dz * levels, dz * gl

    def within(z_lo, z_hi):
        """Where along the ray z is in [z_lo, z_hi], from 0 to length."""
        if d[2] == 0.0:
            return (0.0, float(length)) if z_lo <= p[2] < z_hi else (0.0, 0.0)
        a, b = (z_lo - p[2]) / d[2], (z_hi - p[2]) / d[2]
        return max(min(a, b), 0.0), min(max(a, b), float(length))
    ta, tb = within(0.0, top)
    ts = [ta, tb]
    if d[2] != 0.0:
        k = np.arange(levels + 1)
        t = (k * dz - p[2]) / d[2]
        ts += list(t[(t > ta) & (t < tb)])
    ga, gb = within(0.0, gtop)
    ga, gb = max(ga, ta), min(gb, tb)
    for axis, n in ((0, nx), (1, ny)):
        if d[axis] == 0.0 or gb <= ga:
            continue
        x0, x1 = sorted((p[axis] + d[axis] * ga, p[axis] + d[axis] * gb))
        i = np.arange(math.floor((x0 - lo[axis]) / cell[axis]) - 1,
                      math.ceil((x1 - lo[axis]) / cell[axis]) + 2)
        plane = (lo[axis] + cell[axis] * i.astype(np.float32)).astype(
            np.float64)
        t = (plane - p[axis]) / d[axis]
        ts += list(t[(t > ga) & (t < gb)])
    ts = np.unique(np.asarray(ts, np.float64))
    per_level = np.zeros(levels)
    level_pieces = np.zeros(levels, int)
    per_cell = np.zeros((nx, ny, gl))
    cell_pieces = np.zeros((nx, ny, gl), int)
    if tb > ta:
        a, b = ts[:-1], ts[1:]
        keep = b > a
        a, b = a[keep], b[keep]
        m = 0.5 * (a + b)
        k = np.floor((p[2] + d[2] * m) / dz).astype(int)
        np.add.at(per_level, k, b - a)
        np.add.at(level_pieces, k, 1)
        g = k < gl
        cx = np.floor((p[0] + d[0] * m[g] - lo[0]) / cell[0]).astype(int) % nx
        cy = np.floor((p[1] + d[1] * m[g] - lo[1]) / cell[1]).astype(int) % ny
        np.add.at(per_cell, (cx, cy, k[g]), (b - a)[g])
        np.add.at(cell_pieces, (cx, cy, k[g]), 1)
    return per_level, level_pieces, per_cell, cell_pieces, tb - ta, ts[-1]


@gpu
@pytest.mark.parametrize("which", sorted(PERIODS))
def test_the_air_tally_by_level_and_column(device, which):
    """What a way adds to the profile and the grid (lb_way_grow,
    lb_way_tally, lb_way_up), on average over its points, against the exact
    length of a stretch in each level and each column of the grid: level and
    all but level rays, far along them; grazing down from above the
    profile's top; a wide tiled period crossed many times; a start on
    bounds, each way; out by the top. Weight 1 a metre: molecules of the
    same extinction in every channel, so no colour is favoured."""
    from cloudyview.soar import shader
    cfg = PERIODS[which]
    field = field_on(device, np.zeros((16, 16, 8), np.float32), periodic=True)
    baker = lbk.LightBaker(field)
    d, wgpu = device, field.wgpu
    field.write_uniforms(*SUN)
    scene = field.scene_group()
    module = d.create_shader_module(code=shader.specialize(
        shader.assemble("lightbake"), periodic=True,
        nested=False, uneven_levels=False,
        field_bricks=field.store.bricks) + WAY_KERNEL)
    pipeline = d.create_compute_pipeline(
        layout=d.create_pipeline_layout(bind_group_layouts=[
            field.scene_layout, field.empty_layout,
            baker.layouts["lb_step"]]),
        compute={"module": module, "entry_point": "lb_test_way"})

    levels, bins = lbk.LEVELS, lbk.MU_BINS * lbk.PHI_BINS
    nx, ny, gl = cfg["dims"]
    stride = 3 * levels * bins + lbk.LEVEL_TAIL
    level_words = lbk.LEVEL_COPIES * stride
    p = baker._params()
    layout = lbk.params_layout()
    layout.write(
        p, rayleigh=[1e-9] * 3, rayleigh_height=atmosphere.RAYLEIGH_HEIGHT_M,
        haze_albedo=[1.0] * 3, haze_height=atmosphere.HAZE_HEIGHT_M, air_on=1,
        period=cfg["period"], domain_lo=cfg["lo"], level_dz=lbk.LEVEL_DZ,
        levels=levels,
        grid_cell=np.asarray(cfg["period"]) / np.asarray(cfg["dims"][:2]),
        grid_base=level_words, grid_dims=cfg["dims"])
    storage = baker.storage_usage
    lane_buf = d.create_buffer(size=lbk.LANE_NBYTES, usage=storage)
    status = d.create_buffer(size=lbk.STATUS_NBYTES, usage=storage)
    level_buf = d.create_buffer(size=4 * (level_words + 3 * nx * ny * gl),
                                usage=storage)
    tallies = [d.create_buffer(size=baker.cells * 4 + 8, usage=storage)
               for _ in range(3)]
    phases = d.create_buffer_with_data(
        data=lbk.phase_buffer([scattering.liquid(), None]),
        usage=wgpu.BufferUsage.STORAGE)
    group = baker._group("lb_step", {
        0: baker.params_buf, 1: baker.majorant_buf, 2: lane_buf, 3: status,
        4: tallies[0], 5: tallies[1], 6: tallies[2], 7: phases,
        8: field.dummy_2d, 9: baker.sky_sampler, 17: level_buf})

    for name, start, direction, length in profile_stretches(cfg):
        heading = direction.astype(np.float32)
        whole = length or (lbk.LEVEL_DZ * levels - start[2]) / heading[2]
        want_level, _, want_cell, _, _, _ = profile_exact(
            start, heading, whole, cfg)
        # Counts a metre: all the ways together, on one counter, are well
        # inside its range.
        per_m = 2.0 ** 29 / (WAYS * whole)
        layout.write(p, level_unit=per_m, grid_unit=per_m)
        d.queue.write_buffer(baker.params_buf, 0, p.tobytes())
        lane = np.zeros(lbk.LANE_NBYTES // 4, np.float32)
        lane[0:3] = start
        lane[4:7] = heading
        lane[24:27] = 1.0                   # w0
        lane[28] = start[2]                 # z0
        lane[31] = length                   # air_t: the stretch's length
        d.queue.write_buffer(lane_buf, 0, lane.tobytes())
        enc = d.create_command_encoder()
        enc.clear_buffer(status)
        enc.clear_buffer(level_buf)
        cp = enc.begin_compute_pass()
        cp.set_pipeline(pipeline)
        cp.set_bind_group(0, scene)
        cp.set_bind_group(1, field.empty_group)
        cp.set_bind_group(2, group)
        cp.dispatch_workgroups(WAYS // 64, 1, 1)
        cp.end()
        d.queue.submit([enc.finish()])
        words = np.frombuffer(d.queue.read_buffer(status), np.uint32)
        assert words[3] == 0, (name, words)
        counts = np.frombuffer(d.queue.read_buffer(level_buf), np.uint32)
        prof = counts[:level_words].reshape(lbk.LEVEL_COPIES, stride)[
            :, :3 * levels * bins].reshape(
            lbk.LEVEL_COPIES, levels, bins, 3).sum(axis=(0, 2),
                                                   dtype=np.float64)
        grid = counts[level_words:].reshape(nx, ny, gl, 3).astype(np.float64)
        for c in range(3):
            for got, want in ((prof[:, c], want_level),
                              (grid[..., c], want_cell)):
                got = got / (WAYS * per_m)
                # A way's one point falls in a part of its length with that
                # part's share as the chance; more points, evenly set,
                # scatter less. And a bound may be a few float32 spacings
                # off, a way's length out, or as far as the height's spacing
                # moves it along a ray all but level.
                share = np.clip(want / whole, 0.0, 1.0)
                sigma = whole * np.sqrt(
                    (share * (1 - share) + 1.0 / WAYS) / WAYS)
                off = 16.0 * float(np.spacing(np.float32(whole)))
                if heading[2] != 0.0:
                    off += float(np.spacing(start[2])) / abs(heading[2])
                bad = np.abs(got - want) > 5.5 * sigma + off
                assert not bad.any(), (name, c, np.argwhere(bad)[:5],
                                       got[bad][:5], want[bad][:5])
                total = 5.5 * whole * math.sqrt(1.0 / WAYS) + off
                assert abs(got.sum() - want.sum()) <= total, (
                    name, c, got.sum(), want.sum())


@gpu
def test_a_photon_that_leaves_by_the_top_is_out(device):
    """On these levels the top cell's face, reckoned from its index in
    float32, is 0.1 mm short of the box's top. A photon leaving there at a
    shallow angle must be out, and not enter the box again and again."""
    z = 410.0 + np.cumsum(np.r_[0.0, 20.0 * 1.095 ** np.arange(23)])
    bottom, top = levels.box_z(z)
    face = np.float32(z[-1]) + np.float32(0.5) * np.float32(z[-1] - z[-2])
    assert face < np.float32(top)
    sigma = np.full((32, 32, 24), 2e-3, np.float32)
    field = lbk.FieldOnDevice(
        sigma, bmin=(0.0, 0.0, bottom), bmax=(3200.0, 3200.0, top),
        periodic=True, z_levels=z, device=device)
    light = lbk.LightBaker(field).bake(
        sun_azimuth=SUN[0], sun_elevation=SUN[1], sun_irradiance=E,
        liquid=scattering.liquid(), air=hazy(), photons=1 << 14, rounds=2)
    assert light.stats["sun"]["cut"] == 0
