"""witness's light bake in air (shader/lightbake.wgsl, the head's "The air").

The checks: in air that absorbs nothing, over a cloud that absorbs nothing,
every bit of the sun's light leaves by the top, the floor or the period's
wall; over an empty field the air's profile and what leaves are those of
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

from cloudyview import atmosphere, scattering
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
    mu_dir = np.full(photons, -mu0)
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
    np.testing.assert_allclose(grid.mean(axis=(0, 1)),
                               light.profile[:levels], rtol=2e-3)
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
    # thousands of km. lb_profile found each piece's level and column from a
    # point a millimetre ahead; far along a long stretch the millimetre was
    # lost in the rounding of t or of the height, a ray coming down near
    # level stopped on a bound, and its loop ran to its cap (65,536 pieces)
    # and left the rest untallied: 13 stretches here, and a stratified bake
    # 40 times slow. The cap is now counted and raises, so that loop fails
    # here. What it lost is light within some 5 degrees of level, where in
    # air this thin a photon's path in its level runs to thousands of km and
    # the estimate has too heavy a tail to compare in a test. Compared: the
    # light more than 14.5 degrees from level (the profile's direction bins
    # with |mu| >= 0.25).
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
