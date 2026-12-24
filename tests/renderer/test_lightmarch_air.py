"""witness's march in air (shader/lightmarch/, the head's "The air").

The table of the light the air scatters (lightmarch.air_scattered) is checked
against what it must be: the flux over 4 pi for a phase function that
scatters evenly, the phase function itself for light from one direction.
Then the march over an empty tiled box: along vertical rays, above, below
and through the box, the radiance is an integral that numpy does here from
the air's closed forms and the bake's own table, the first scattering of
the beam and the rest apart. The GPU ones skip without a real adapter.
"""

import math

import numpy as np
import pytest

from cloudyview import atmosphere, scattering
from cloudyview.soar import lightbake as lbk
from cloudyview.soar import lightmarch as lmh
from cloudyview.soar.pathtracer import SUN_HALF_ANGLE_DEG, air_numbers
from cloudyview.soar.uniforms import ViewState
from tests.conftest import soar_gpu_adapter

gpu = pytest.mark.skipif(soar_gpu_adapter() is None,
                         reason="needs a real GPU adapter")
VOXEL = 50.0
FLOOR_Z = 1000.0
SHAPE = (16, 16, 8)
SUN = (150.0, 35.0)
E = (1.0, 1.0, 1.0)


@pytest.fixture(scope="module")
def device():
    if soar_gpu_adapter() is None:
        pytest.skip("needs a real GPU adapter")
    import wgpu
    return wgpu.gpu.request_adapter_sync(
        power_preference="high-performance").request_device_sync()


def hazy():
    return atmosphere.Air(haze_dry=0.3 / atmosphere.HAZE_HEIGHT_M
                          / float(atmosphere.haze_growth(0.6)),
                          relative_humidity=0.6)


def test_even_scattering_gives_the_flux_over_four_pi():
    rng = np.random.default_rng(3)
    radiance = rng.random((5, lbk.MU_BINS, lbk.PHI_BINS, 3))
    _, haze = lmh.air_scattered(radiance, 0.0)
    assert haze.shape == (5, lmh.J_MU_NODES, lmh.J_PHI_NODES, 3)
    flux = radiance.sum(axis=(1, 2)) * 4.0 * math.pi / (
        lbk.MU_BINS * lbk.PHI_BINS)
    np.testing.assert_allclose(haze, np.broadcast_to(
        (flux / (4.0 * math.pi))[:, None, None, :], haze.shape), rtol=1e-9)


@pytest.mark.parametrize("g", [0.0, 0.7])
def test_light_from_one_bin_is_scattered_by_the_phase_function(g):
    # All the light in one bin far from the directions it is scattered
    # into: J is the bin's radiance times its solid angle times p at the
    # angle between the bin's middle and the direction, to within p's
    # change over the bin.
    nm, nf = lbk.MU_BINS, lbk.PHI_BINS
    radiance = np.zeros((1, nm, nf, 3))
    radiance[0, 5, 3] = 1.0
    molecules, haze = lmh.air_scattered(radiance, g)
    solid = 4.0 * math.pi / (nm * nf)
    src = lmh._bin_directions((5 + 0.5) * 2.0 / nm - 1.0,
                              (3 + 0.5) * math.pi / nf)
    w = lmh._bin_directions(*lmh.air_nodes())
    mirror = src * np.array([1.0, -1.0, 1.0])
    for out in [(20, 10), (12, 16), (24, 0), (2, 0)]:
        c = np.array([w[out] @ src, w[out] @ mirror])
        p_hg = (1 - g * g) / (4 * math.pi * (1 + g * g - 2 * g * c) ** 1.5)
        p_r = 3.0 / (16.0 * math.pi) * (1 + c * c)
        np.testing.assert_allclose(haze[0, out[0], out[1], 0],
                                   solid * p_hg.mean(), rtol=0.03)
        np.testing.assert_allclose(molecules[0, out[0], out[1], 0],
                                   solid * p_r.mean(), rtol=0.03)


def column(air: atmosphere.Air, light: lbk.BakedLight, march: lmh.LightMarcher,
           z0: float, up: bool) -> tuple:
    """The radiance along a vertical ray from height z0, from numpy: the
    first scattering of the beam and the rest, J from the bake's table."""
    desc = light.air
    rayleigh = np.asarray(desc["rayleigh"])
    albedo = np.asarray(desc["haze_albedo"])
    dz = 0.5
    # Up to where no air is left (the march takes the air above the
    # profile's top in closed form, J as at the top).
    zs = (np.arange(z0, 120000.0, dz) + 0.5 * dz if up
          else np.arange(z0, 0.0, -dz) - 0.5 * dz)
    molecules = rayleigh * np.exp(-zs / desc["rayleigh_height"])[:, None]
    haze = desc["haze"] * np.exp(-zs / desc["haze_height"])[:, None]
    k = molecules + haze
    seen = np.exp(-(np.cumsum(k * dz, axis=0) - 0.5 * k * dz))
    # The light scattered toward the camera travels down a ray looking up:
    # the table's first row of directions, straight down.
    row = 0 if up else lmh.J_MU_NODES - 1
    level = np.clip(zs / light.level_dz - 0.5, 0, light.profile.shape[0] - 1)
    lo = np.floor(level).astype(int)
    hi = np.minimum(lo + 1, light.profile.shape[0] - 1)
    f = (level - lo)[:, None]
    jm, jh = (j[:, row, 0] for j in march.air_j)
    rest = (molecules * (jm[lo] * (1 - f) + jm[hi] * f)
            + haze * albedo * (jh[lo] * (1 - f) + jh[hi] * f))
    sun = lbk.sun_direction(*SUN)
    mu = sun[2] if up else -sun[2]
    toward_sun = (rayleigh * desc["rayleigh_height"]
                  * np.exp(-zs / desc["rayleigh_height"])[:, None]
                  + desc["haze"] * desc["haze_height"]
                  * np.exp(-zs / desc["haze_height"])[:, None]) / sun[2]
    g = desc["haze_g"]
    p_hg = (1 - g * g) / (4 * math.pi * (1 + g * g - 2 * g * mu) ** 1.5)
    p_r = 3.0 / (16.0 * math.pi) * (1 + mu * mu)
    first = (molecules * p_r + haze * albedo * p_hg) * np.exp(-toward_sun)
    return ((first * seen).sum(axis=0) * dz, (rest * seen).sum(axis=0) * dz)


@gpu
def test_clear_air_on_vertical_rays_is_the_integral(device):
    p = scattering.liquid()
    sigma = np.zeros(SHAPE, np.float32)
    field = lbk.FieldOnDevice(
        sigma, bmin=(0.0, 0.0, FLOOR_Z),
        bmax=(SHAPE[0] * VOXEL, SHAPE[1] * VOXEL,
              FLOOR_Z + SHAPE[2] * VOXEL), periodic=True, device=device)
    baker = lbk.LightBaker(field)
    air = hazy()
    light = baker.bake(sun_azimuth=SUN[0], sun_elevation=SUN[1],
                       sun_irradiance=E, liquid=p, air=air,
                       photons=1 << 22, rounds=4)
    march = lmh.LightMarcher(baker, light, liquid=p)
    light.require_air(air)
    # Above the box, below it, and through it each way.
    for z0, up in [(200.0, False), (3000.0, True), (200.0, True),
                   (3000.0, False)]:
        view = ViewState(camera_position=[400.0, 400.0, z0], azimuth=0.0,
                         elevation=90.0 if up else -90.0, fov=0.5,
                         output_size=(8, 8), render_size=(8, 8),
                         sun_azimuth=SUN[0], sun_elevation=SUN[1])
        first, rest = column(air, light, march, z0, up)
        # Each pixel's rays read the air at their own jittered points: the
        # image's mean (every ray within a quarter degree of vertical).
        got_first = march.render(view, even_gain=0.0).radiance.mean(
            axis=(0, 1))
        got_rest = march.render(view, first_gain=0.0).radiance.mean(
            axis=(0, 1))
        np.testing.assert_allclose(got_first, first, rtol=0.01,
                                   err_msg=f"first, from {z0} m, up {up}")
        np.testing.assert_allclose(got_rest, rest, rtol=0.01,
                                   err_msg=f"rest, from {z0} m, up {up}")


@gpu
def test_the_airs_cells_are_shorter_toward_the_sun(device):
    """Under broken cloud and a low sun, a flight's long cells of air are cut
    where the haze sends the beam at the camera, to High's: a frame toward the
    sun is no noisier than High's cells make it. Away from the sun they are as
    long as the tier says, and noisier. Neither moves the mean."""
    sigma = np.zeros(SHAPE, np.float32)
    sigma[::4, :, -3:] = sigma[1::4, :, -3:] = 0.05
    p = scattering.liquid()
    field = lbk.FieldOnDevice(
        sigma, bmin=(0.0, 0.0, FLOOR_Z),
        bmax=(SHAPE[0] * VOXEL, SHAPE[1] * VOXEL,
              FLOOR_Z + SHAPE[2] * VOXEL), periodic=True, device=device)
    baker = lbk.LightBaker(field)
    light = baker.bake(sun_azimuth=90.0, sun_elevation=8.0, sun_irradiance=E,
                       liquid=p, air=hazy(), photons=1 << 18, rounds=2)
    march = lmh.LightMarcher(baker, light, liquid=p)
    noise = {}
    for name, azimuth in (("toward", 90.0), ("away", 270.0)):
        view = ViewState(camera_position=[400.0, 400.0, FLOOR_Z + 50.0],
                         azimuth=azimuth, elevation=0.0, fov=20.0,
                         output_size=(48, 32), render_size=(48, 32),
                         sun_azimuth=90.0, sun_elevation=8.0)
        for cells in ((0.05, 500.0), (0.2, 1500.0)):
            frames = np.stack([march.render(
                view, seed=s, sub=1, sun_disc=False, air_dtau=cells[0],
                air_dz=cells[1]).radiance[..., 1] for s in range(24)])
            noise[name, cells[0]] = (frames.std(axis=0).mean(), frames.mean())
    for name in ("toward", "away"):
        fine, coarse = noise[name, 0.05], noise[name, 0.2]
        assert coarse[1] == pytest.approx(fine[1], rel=0.02)
        ratio = coarse[0] / fine[0]
        assert (ratio < 1.02) if name == "toward" else (ratio > 1.1), noise


def the_disc(device, sigma, floor_z, elevation, camera_z):
    """The sun's disc as a camera aimed at it sees it through hazy air: the
    picture with the disc less the one without, for the pixels well inside
    the disc, and the sine of each one's elevation."""
    p = scattering.liquid()
    field = lbk.FieldOnDevice(
        sigma, bmin=(0.0, 0.0, floor_z),
        bmax=(sigma.shape[0] * VOXEL, sigma.shape[1] * VOXEL,
              floor_z + sigma.shape[2] * VOXEL), periodic=True, device=device)
    baker = lbk.LightBaker(field)
    light = baker.bake(sun_azimuth=SUN[0], sun_elevation=elevation,
                       sun_irradiance=E, liquid=p, air=hazy(),
                       photons=1 << 16, rounds=2)
    march = lmh.LightMarcher(baker, light, liquid=p)
    n, fov = 48, 0.4
    view = ViewState(camera_position=[400.0, 400.0, camera_z],
                     azimuth=SUN[0], elevation=elevation, fov=fov,
                     output_size=(n, n), render_size=(n, n),
                     sun_azimuth=SUN[0], sun_elevation=elevation)
    with_it, without = (march.render(view, sub=4, sun_disc=on).radiance
                        .astype(np.float64) for on in (True, False))
    # A picture this narrow is flat: a pixel's place in it is its angle.
    t = np.radians(fov) * ((np.arange(n) + 0.5) / n - 0.5)
    inside = np.hypot(t[:, None], t[None, :]) < np.radians(0.18)
    up = np.sin(np.radians(elevation) - np.broadcast_to(t[:, None], (n, n)))
    return (with_it - without)[inside], up[inside]


def through_the_air(z, up):
    """The disc's radiance seen from height z through all the air, and no
    cloud, along rays of these sines of the elevation."""
    d = air_numbers(hazy())
    column = (np.asarray(d["rayleigh"]) * d["rayleigh_height"]
              * math.exp(-z / d["rayleigh_height"])
              + d["haze_most"] * d["haze_height"]
              * math.exp(-z / d["haze_height"]))
    solid = 2.0 * math.pi * (1.0 - math.cos(math.radians(SUN_HALF_ANGLE_DEG)))
    return np.asarray(E) / solid * np.exp(-column / up[:, None])


@gpu
@pytest.mark.parametrize("elevation", [0.5, 1.5, 3.0, 20.0])
def test_the_suns_disc_is_dimmed_by_all_the_air(device, elevation):
    """A ray toward a low sun is given up in the air, below the march's
    cutoff. The disc was then shown through what the ray had left there, up
    to 0.003 of a disc some 46000 times as bright as a sunlit white wall: a
    false sun, where the air lets nothing through."""
    got, up = the_disc(device, np.zeros(SHAPE, np.float32), FLOOR_Z,
                       elevation, 200.0)
    np.testing.assert_allclose(got, through_the_air(200.0, up), rtol=0.03,
                               atol=1e-3)


@gpu
def test_cloud_past_where_a_ray_is_given_up_hides_the_sun(device):
    """A ray given up in the air never reaches the cloud beyond. Here what
    all the air leaves of the disc is still many times a sunlit white wall,
    and a cloud 22 deep along the ray stands before the sun, past the height
    where the ray is given up."""
    elevation, base = 2.5, 6000.0
    sigma = np.full(SHAPE, 1.0 / (SHAPE[2] * VOXEL), np.float32)
    got, up = the_disc(device, sigma, base, elevation, 200.0)
    clear = through_the_air(200.0, up)
    assert clear[:, 0].max() > 1.0
    # Where a ray is spent: the air's optical depth from the camera has
    # passed the cutoff's in every channel.
    below = clear / through_the_air(base, up)
    assert below.max() < lmh.CUTOFF
    assert got.max() < 1e-3


@gpu
def test_a_light_baked_in_air_takes_no_sky_table(device):
    p = scattering.liquid()
    sigma = np.zeros((8, 8, 4), np.float32)
    field = lbk.FieldOnDevice(
        sigma, bmin=(0.0, 0.0, FLOOR_Z),
        bmax=(8 * VOXEL, 8 * VOXEL, FLOOR_Z + 4 * VOXEL), periodic=True,
        device=device)
    baker = lbk.LightBaker(field)
    light = baker.bake(sun_azimuth=SUN[0], sun_elevation=SUN[1],
                       sun_irradiance=E, liquid=p, air=hazy(),
                       photons=1 << 16, rounds=2)
    with pytest.raises(ValueError, match="sky"):
        lmh.LightMarcher(baker, light, liquid=p, sky=np.zeros((4, 8, 3)))


@gpu
def test_the_march_draws_the_floor_its_light_was_baked_over(device, tmp_path):
    """A light baked in air over the black floor is drawn over the black
    floor only, and one over the sea only over the sea at its wind; the
    saved light keeps its floor."""
    p = scattering.liquid()
    sigma = np.zeros((8, 8, 4), np.float32)
    field = lbk.FieldOnDevice(
        sigma, bmin=(0.0, 0.0, FLOOR_Z),
        bmax=(8 * VOXEL, 8 * VOXEL, FLOOR_Z + 4 * VOXEL), periodic=True,
        device=device)
    baker = lbk.LightBaker(field)
    v = ViewState(camera_position=[200.0, 200.0, 100.0], azimuth=SUN[0],
                  elevation=-20.0, fov=40.0, output_size=(16, 12),
                  render_size=(16, 12), sun_azimuth=SUN[0],
                  sun_elevation=SUN[1])
    kw = dict(sun_azimuth=SUN[0], sun_elevation=SUN[1], sun_irradiance=E,
              liquid=p, air=hazy(), photons=1 << 16, rounds=2)
    black = baker.bake(**kw)
    sea = baker.bake(**kw, wind_speed=5.0)
    path = tmp_path / "sea.npz"
    sea.save(path)
    sea = lbk.BakedLight.load(path)
    assert sea.wind_speed == 5.0
    on_black = lmh.LightMarcher(baker, black, liquid=p)
    on_sea = lmh.LightMarcher(baker, sea, liquid=p)
    on_black.render(v)
    on_sea.render(v, wind_speed=5.0)
    with pytest.raises(ValueError, match="black floor"):
        on_black.render(v, wind_speed=5.0)
    with pytest.raises(ValueError, match="the sea at 5.0 m/s"):
        on_sea.render(v)
    with pytest.raises(ValueError, match="the sea at 5.0 m/s"):
        on_sea.render(v, wind_speed=7.0)


def test_the_light_into_the_water_is_the_profile_through_the_surface():
    """sea_down of an even radiance is pi times the share of it that
    Fresnel's surface lets through (cosine weighted), by quadrature; light
    travelling up does not go in; and the Fresnel is the shader's."""
    import re
    from pathlib import Path
    text = (Path(lmh.__file__).parent / "shader" / "transport.wgsl").read_text()
    assert float(re.search(r"MC_WATER_N: f32 = ([0-9.]+);", text)[1]) \
        == lmh.WATER_N
    levels, nm, nf = 3, lbk.MU_BINS, lbk.PHI_BINS
    even = np.ones((levels, nm, nf, 3), np.float32) * np.float32(0.7)
    mu = (np.arange(200000) + 0.5) / 200000
    through = 2.0 * np.mean((1.0 - lmh.fresnel(mu)) * mu)
    np.testing.assert_allclose(lmh.sea_down(even), 0.7 * math.pi * through,
                               rtol=1e-6)
    up = even.copy()
    up[:, :nm // 2] = 0.0
    assert np.all(lmh.sea_down(up) == 0.0)
    # Only the lowest level counts.
    other = even.copy()
    other[1:] = 5.0
    np.testing.assert_array_equal(lmh.sea_down(other), lmh.sea_down(even))
    w = lmh.sea_down_weights(nm)
    assert w.dtype == np.float64 and w.shape == (nm,)
    assert np.all(w[nm // 2:] == 0.0) and np.all(w[:nm // 2] > 0.0)


def _march_words(**over):
    args = dict(
        size=[333, 177], sub=3, seed=12345, cell_dims=[17, 13, 9],
        cell_size=[61.7, 59.3, 47.1], cell_voxels=8, tau_divisor=2,
        step_voxel=23.3, step_voxels=0.7, near_voxels=13.0, tau_steps=98765,
        sun_irradiance=[1588.0, 1859.0, 1891.0], sun_half_angle_deg=0.2665,
        sky_on=True, liquid_coalbedo=[1e-4, 3e-4, 7e-4],
        liquid_asymmetry=[0.86, 0.857, 0.853], ice_coalbedo=None,
        ice_asymmetry=None, mixed=False, through=0, sun_disc=True,
        beam_thinned=True, even_gain=1.0, first_gain=1.0,
        air={"desc": lbk.air_description(atmosphere.Air(
                 haze_dry=4e-5, relative_humidity=0.85)),
             "level_dz": 125.0, "levels": 97, "air_dtau": 0.05,
             "air_dz": 250.0, "grid_top": 3000.0, "grid": None})
    args.update(over)
    return lmh.march_params(**args)


def test_the_ray_on_and_the_waters_body_have_their_words():
    """LmParams' last words: the light into the water (with air and the
    sea), the ray on from the sea's step, the camera ray's unless given,
    the tangent of the angle a far step is as long as, 0 unless given,
    and the share of its leg's light at which a ray in cloud is closed."""
    sea = {"wind_speed": 5.0, "fov": 60.0, "down": [0.25, 0.5, 0.75]}
    p = _march_words(sea=sea)
    layout = lmh.params_layout()
    read = layout.read

    def but(block, name):
        """The block with one member zeroed."""
        block = block.copy()
        layout.write(block, **{name: 0.0})
        return block
    assert read(p, "lod_tan") == 0.0
    assert read(p, "close_at") == np.float32(lmh.CLOSE_AT)
    far = _march_words(sea=sea, lod_degrees=1.8)
    assert read(far, "lod_tan") == np.float32(math.tan(math.radians(1.8)))
    np.testing.assert_array_equal(but(far, "lod_tan"), p)
    sooner = _march_words(sea=sea, close_at=0.03)
    assert read(sooner, "close_at") == np.float32(0.03)
    np.testing.assert_array_equal(but(sooner, "close_at"), but(p, "close_at"))
    for share in (0.0, 1.0, -0.1):
        with pytest.raises(ValueError, match="close_at is a share"):
            _march_words(close_at=share)
    np.testing.assert_array_equal(read(p, "sea_down"),
                                  np.float32([0.25, 0.5, 0.75]))
    assert read(p, "on_step") == np.float32(0.7 * 23.3) == read(p, "step")
    assert read(_march_words(sea=sea, on_step_voxels=2.8), "on_step") \
        == np.float32(2.8 * 23.3)
    assert np.all(read(_march_words(), "sea_down") == 0.0)
    with pytest.raises(ValueError, match="comes with air"):
        _march_words(sea=dict(sea, down=None))
    with pytest.raises(ValueError, match="comes with air"):
        _march_words(sea=sea, air=None)
